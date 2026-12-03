/**
 * @file PublicProxy.Posix.cpp
 * @brief Networking.PublicProxy over POSIX sockets.
 */

module;

#include <arpa/inet.h>
#include <errno.h>
#include <fcntl.h>
#include <netdb.h>
#include <netinet/in.h>
#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>

module Networking.PublicProxy;

import std;

namespace Mila::Networking
{
    namespace
    {
        constexpr std::size_t kMostHeadBytes = 64 * 1024;
        constexpr int kPollMilliseconds = 100;
        constexpr std::chrono::seconds kHeadTime{ 30 };
        constexpr std::chrono::seconds kConnectTime{ 30 };

        class Socket
        {
        public:

            Socket() = default;

            explicit Socket( int value ) : value_( value )
            {
                if ( value_ < 0 )
                {
                    return;
                }

                // Another program this process starts must not hold the connection open, and a peer that has gone is an
                // error to read, never a signal that ends the process.
                fcntl( value_, F_SETFD, FD_CLOEXEC );
                fcntl( value_, F_SETFL, fcntl( value_, F_GETFL ) | O_NONBLOCK );
#ifdef SO_NOSIGPIPE
                const int on = 1;
                setsockopt( value_, SOL_SOCKET, SO_NOSIGPIPE, &on, sizeof( on ) );
#endif
            }

            Socket( Socket&& other ) noexcept : value_( std::exchange( other.value_, -1 ) )
            {
            }

            Socket& operator=( Socket&& other ) noexcept
            {
                std::swap( value_, other.value_ );

                return *this;
            }

            ~Socket()
            {
                if ( value_ >= 0 )
                {
                    ::close( value_ );
                }
            }

            [[nodiscard]] int get() const noexcept
            {
                return value_;
            }

            [[nodiscard]] explicit operator bool() const noexcept
            {
                return value_ >= 0;
            }

        private:

            int value_{ -1 };
        };

#ifdef MSG_NOSIGNAL
        constexpr int kSendFlags = MSG_NOSIGNAL;
#else
        constexpr int kSendFlags = 0;
#endif

        bool wouldBlock() noexcept
        {
            return errno == EAGAIN || errno == EWOULDBLOCK || errno == EINTR;
        }

        /// Whether the socket became ready for `events` before the deadline; false when stop was requested first.
        bool waitFor( int socket, short events, const std::stop_token& stop, std::chrono::steady_clock::time_point deadline )
        {
            while ( !stop.stop_requested() && std::chrono::steady_clock::now() < deadline )
            {
                pollfd waiting{ socket, events, 0 };

                if ( poll( &waiting, 1, kPollMilliseconds ) > 0 )
                {
                    return true;
                }
            }

            return false;
        }

        bool sendAll( int socket, std::string_view bytes, const std::stop_token& stop )
        {
            const auto deadline = std::chrono::steady_clock::now() + kConnectTime;

            while ( !bytes.empty() )
            {
                const ssize_t sent = send( socket, bytes.data(), bytes.size(), kSendFlags );

                if ( sent > 0 )
                {
                    bytes.remove_prefix( static_cast<std::size_t>( sent ) );
                }
                else if ( !wouldBlock() || !waitFor( socket, POLLOUT, stop, deadline ) )
                {
                    return false;
                }
            }

            return true;
        }

        struct Destination
        {
            std::string host;
            std::string port;
        };

        /// `host:port` or `[address]:port`; without a port, the one given. Nothing when it is neither.
        std::optional<Destination> destination( std::string_view authority, std::string_view default_port )
        {
            // A name and password before the host are the request's own and no part of it.
            if ( const std::size_t at = authority.rfind( '@' ); at != std::string_view::npos )
            {
                authority.remove_prefix( at + 1 );
            }

            Destination found;
            std::size_t after = 0;

            if ( authority.starts_with( '[' ) )
            {
                const std::size_t close = authority.find( ']' );

                if ( close == std::string_view::npos )
                {
                    return std::nullopt;
                }

                found.host = authority.substr( 1, close - 1 );
                after = close + 1;
            }
            else
            {
                after = std::min( authority.find( ':' ), authority.size() );
                found.host = authority.substr( 0, after );
            }

            const std::string_view rest = authority.substr( after );
            found.port = rest.empty() ? default_port : rest.substr( 1 );

            const bool digits = !found.port.empty() && found.port.size() <= 5 && std::ranges::all_of( found.port,
                []( char character ) { return character >= '0' && character <= '9'; } );
            const bool named = !found.host.empty() && std::ranges::none_of( found.host,
                []( unsigned char character ) { return character <= ' ' || character == 0x7f || character == '/'; } );

            if ( !digits || !named || ( !rest.empty() && rest.front() != ':' ) || std::stoi( found.port ) > 65535 || std::stoi( found.port ) == 0 )
            {
                return std::nullopt;
            }

            return found;
        }

        bool sameLetters( std::string_view left, std::string_view right )
        {
            return std::ranges::equal( left, right, []( unsigned char a, unsigned char b ) { return std::tolower( a ) == std::tolower( b ); } );
        }

        std::span<const std::uint8_t> addressBytes( const sockaddr* address )
        {
            if ( address->sa_family == AF_INET )
            {
                return { reinterpret_cast<const std::uint8_t*>( &reinterpret_cast<const sockaddr_in*>( address )->sin_addr ), 4 };
            }

            if ( address->sa_family == AF_INET6 )
            {
                return { reinterpret_cast<const std::uint8_t*>( &reinterpret_cast<const sockaddr_in6*>( address )->sin6_addr ), 16 };
            }

            return {};
        }
    }

    struct PublicProxy::State
    {
        struct Client
        {
            std::jthread thread;
            std::shared_ptr<std::atomic<bool>> done;
        };

        AddressCheck allowed;
        Socket listener;
        unsigned short port{ 0 };

        mutable std::mutex mutex;
        std::vector<std::string> refused;

        // Touched by the accepting thread alone until it is joined.
        std::list<Client> clients;
        std::jthread accepting;

        void accept( const std::stop_token& stop )
        {
            while ( !stop.stop_requested() )
            {
                pollfd waiting{ listener.get(), POLLIN, 0 };

                if ( poll( &waiting, 1, kPollMilliseconds ) <= 0 )
                {
                    continue;
                }

                clients.remove_if( []( const Client& client ) { return client.done->load(); } );

                Socket socket( ::accept( listener.get(), nullptr, nullptr ) );

                if ( !socket )
                {
                    // Out of descriptors, say: a moment for a connection to end, never a busy loop.
                    std::this_thread::sleep_for( std::chrono::milliseconds( 10 ) );

                    continue;
                }

                auto done = std::make_shared<std::atomic<bool>>( false );
                std::jthread thread( [this, done, client = std::move( socket )]( const std::stop_token& ending )
                    {
                        try
                        {
                            serve( client.get(), ending );
                        } catch ( const std::exception& ) {
                            // One connection's failure is that client's to see, as a closed connection.
                        }

                        done->store( true );
                    } );

                clients.push_back( { std::move( thread ), std::move( done ) } );
            }
        }

        void answer( int client, std::string_view status, std::string_view why, const std::stop_token& stop ) const
        {
            sendAll( client, std::format( "HTTP/1.1 {}\r\nContent-Type: text/plain\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                status, why.size(), why ), stop );
        }

        /// A connection to the first address of the host that is allowed and answers.
        Socket connectTo( const Destination& to, const std::stop_token& stop, bool& any_allowed ) const
        {
            addrinfo wanted{};
            wanted.ai_family = AF_UNSPEC;
            wanted.ai_socktype = SOCK_STREAM;
            addrinfo* found = nullptr;

            any_allowed = true;

            if ( getaddrinfo( to.host.c_str(), to.port.c_str(), &wanted, &found ) != 0 )
            {
                return {};
            }

            const std::unique_ptr<addrinfo, decltype( &freeaddrinfo )> freeing( found, freeaddrinfo );
            any_allowed = false;

            for ( const addrinfo* each = found; each != nullptr && !stop.stop_requested(); each = each->ai_next )
            {
                if ( !allowed( addressBytes( each->ai_addr ) ) )
                {
                    continue;
                }

                any_allowed = true;
                Socket server( socket( each->ai_family, SOCK_STREAM, 0 ) );

                if ( !server )
                {
                    continue;
                }

                if ( connect( server.get(), each->ai_addr, each->ai_addrlen ) == 0 )
                {
                    return server;
                }

                if ( errno != EINPROGRESS || !waitFor( server.get(), POLLOUT, stop, std::chrono::steady_clock::now() + kConnectTime ) )
                {
                    continue;
                }

                int error = 0;
                socklen_t length = sizeof( error );

                if ( getsockopt( server.get(), SOL_SOCKET, SO_ERROR, &error, &length ) == 0 && error == 0 )
                {
                    return server;
                }
            }

            return {};
        }

        /// Carries bytes both ways until both sides have finished, one has failed, or stop is requested.
        static void relay( int client, int server, const std::stop_token& stop )
        {
            struct Way
            {
                int from;
                int to;
                std::array<char, 16 * 1024> buffer{};
                std::size_t begin{ 0 };
                std::size_t end{ 0 };
                bool finished{ false };
            };

            auto ways = std::make_unique<std::array<Way, 2>>();
            ( *ways )[ 0 ].from = ( *ways )[ 1 ].to = client;
            ( *ways )[ 0 ].to = ( *ways )[ 1 ].from = server;

            while ( !stop.stop_requested() && !( ( *ways )[ 0 ].finished && ( *ways )[ 1 ].finished ) )
            {
                std::array<pollfd, 2> waiting{ { { client, 0, 0 }, { server, 0, 0 } } };

                for ( const Way& way : *ways )
                {
                    if ( way.finished )
                    {
                        continue;
                    }

                    const bool holding = way.begin != way.end;
                    pollfd& ready = waiting[ ( holding ? way.to : way.from ) == client ? 0 : 1 ];
                    ready.events = static_cast<short>( ready.events | ( holding ? POLLOUT : POLLIN ) );
                }

                // A socket nothing waits on still reports its end, which would wake this loop at once, over and over.
                for ( pollfd& each : waiting )
                {
                    if ( each.events == 0 )
                    {
                        each.fd = -1;
                    }
                }

                if ( poll( waiting.data(), waiting.size(), kPollMilliseconds ) <= 0 )
                {
                    continue;
                }

                for ( Way& way : *ways )
                {
                    if ( way.finished )
                    {
                        continue;
                    }

                    if ( way.begin == way.end )
                    {
                        const ssize_t count = recv( way.from, way.buffer.data(), way.buffer.size(), 0 );

                        if ( count == 0 )
                        {
                            shutdown( way.to, SHUT_WR );
                            way.finished = true;

                            continue;
                        }

                        if ( count < 0 )
                        {
                            if ( !wouldBlock() )
                            {
                                return;
                            }

                            continue;
                        }

                        way.begin = 0;
                        way.end = static_cast<std::size_t>( count );
                    }

                    const ssize_t sent = send( way.to, way.buffer.data() + way.begin, way.end - way.begin, kSendFlags );

                    if ( sent > 0 )
                    {
                        way.begin += static_cast<std::size_t>( sent );
                    }
                    else if ( !wouldBlock() )
                    {
                        return;
                    }
                }
            }
        }

        void serve( int client, const std::stop_token& stop )
        {
            std::string received;
            std::size_t head = std::string::npos;
            const auto deadline = std::chrono::steady_clock::now() + kHeadTime;

            while ( ( head = received.find( "\r\n\r\n" ) ) == std::string::npos )
            {
                if ( received.size() > kMostHeadBytes )
                {
                    answer( client, "431 Request Header Fields Too Large", "The request's headers are too long.\n", stop );

                    return;
                }

                if ( !waitFor( client, POLLIN, stop, deadline ) )
                {
                    return;
                }

                std::array<char, 4096> buffer{};
                const ssize_t count = recv( client, buffer.data(), buffer.size(), 0 );

                if ( count == 0 || ( count < 0 && !wouldBlock() ) )
                {
                    return;
                }

                if ( count > 0 )
                {
                    received.append( buffer.data(), static_cast<std::size_t>( count ) );
                }
            }

            const std::string_view first = std::string_view( received ).substr( 0, received.find( "\r\n" ) );
            const std::size_t method_end = first.find( ' ' );
            const std::size_t target_end = first.rfind( ' ' );

            if ( method_end == std::string_view::npos || target_end <= method_end + 1 )
            {
                answer( client, "400 Bad Request", "This is Mila's proxy, and the request was not one it reads.\n", stop );

                return;
            }

            const std::string_view method = first.substr( 0, method_end );
            const std::string_view target = first.substr( method_end + 1, target_end - method_end - 1 );
            const bool tunnel = method == "CONNECT";
            constexpr std::string_view kScheme = "http://";

            std::string_view authority = target;
            std::string path;

            if ( !tunnel )
            {
                if ( target.size() < kScheme.size() || !sameLetters( target.substr( 0, kScheme.size() ), kScheme ) )
                {
                    answer( client, "400 Bad Request", "This is Mila's proxy, and the request was not one it reads.\n", stop );

                    return;
                }

                authority.remove_prefix( kScheme.size() );
                const std::size_t slash = std::min( authority.find_first_of( "/?" ), authority.size() );
                path = authority.substr( slash );
                authority = authority.substr( 0, slash );

                if ( !path.starts_with( '/' ) )
                {
                    path.insert( path.begin(), '/' );
                }
            }

            const std::optional<Destination> to = destination( authority, tunnel ? "443" : "80" );

            if ( !to )
            {
                answer( client, "400 Bad Request", "The request names no host and port Mila's proxy can read.\n", stop );

                return;
            }

            bool any_allowed = false;
            const Socket server = connectTo( *to, stop, any_allowed );

            if ( !server )
            {
                if ( !any_allowed )
                {
                    {
                        const std::lock_guard lock( mutex );

                        if ( std::ranges::find( refused, to->host ) == refused.end() )
                        {
                            refused.push_back( to->host );
                        }
                    }

                    answer( client, "403 Forbidden", "Mila connects a command only to public internet addresses, and this is not one.\n", stop );

                    return;
                }

                answer( client, "502 Bad Gateway", "The host was not found or did not answer.\n", stop );

                return;
            }

            const std::string_view body = std::string_view( received ).substr( head + 4 );
            bool begun = false;

            if ( tunnel )
            {
                begun = sendAll( client, "HTTP/1.1 200 Connection established\r\n\r\n", stop ) && sendAll( server.get(), body, stop );
            }
            else
            {
                // One request a connection, so a later one on it, for another host, cannot follow the first unchecked.
                std::string request = std::format( "{} {} HTTP/1.1\r\n", method, path );

                for ( const auto part : std::views::split( std::string_view( received ).substr( first.size() + 2, head - first.size() - 2 ), std::string_view( "\r\n" ) ) )
                {
                    const std::string_view line( part.begin(), part.end() );
                    const std::string_view name = line.substr( 0, line.find( ':' ) );

                    if ( line.empty() || sameLetters( name, "connection" ) || sameLetters( name, "keep-alive" )
                        || ( name.size() > 6 && sameLetters( name.substr( 0, 6 ), "proxy-" ) ) )
                    {
                        continue;
                    }

                    request += std::format( "{}\r\n", line );
                }

                request += "Connection: close\r\n\r\n";
                begun = sendAll( server.get(), request, stop ) && sendAll( server.get(), body, stop );
            }

            if ( begun )
            {
                relay( client, server.get(), stop );
            }
        }
    };

    PublicProxy::PublicProxy( AddressCheck allowed )
        : state_( std::make_unique<State>() )
    {
        state_->allowed = std::move( allowed );
        state_->listener = Socket( socket( AF_INET, SOCK_STREAM, 0 ) );

        sockaddr_in address{};
        address.sin_family = AF_INET;
        address.sin_addr.s_addr = htonl( INADDR_LOOPBACK );
        socklen_t length = sizeof( address );

        if ( !state_->listener || bind( state_->listener.get(), reinterpret_cast<const sockaddr*>( &address ), sizeof( address ) ) != 0
            || listen( state_->listener.get(), 64 ) != 0
            || getsockname( state_->listener.get(), reinterpret_cast<sockaddr*>( &address ), &length ) != 0 )
        {
            throw std::runtime_error( std::format( "the network for the command could not be opened: {}", std::generic_category().message( errno ) ) );
        }

        state_->port = ntohs( address.sin_port );
        state_->accepting = std::jthread( [state = state_.get()]( const std::stop_token& stop ) { state->accept( stop ); } );
    }

    PublicProxy::~PublicProxy()
    {
        state_->accepting.request_stop();
        state_->accepting.join();

        for ( State::Client& client : state_->clients )
        {
            client.thread.request_stop();
        }

        state_->clients.clear();
    }

    unsigned short PublicProxy::port() const noexcept
    {
        return state_->port;
    }

    std::vector<std::string> PublicProxy::refused() const
    {
        const std::lock_guard lock( state_->mutex );

        return state_->refused;
    }
}
