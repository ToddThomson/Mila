/**
 * @file PublicProxy.cpp
 * @brief The proxy a contained command reaches the network through: an address its check allows is reached beside one it
 *        refuses (ContainedPrograms.md 11.4).
 */

#include <gtest/gtest.h>
#include <algorithm>
#include <chrono>
#include <format>
#include <optional>
#include <span>
#include <string>
#include <string_view>

#include "Common/LoopbackServer.h"

#include <ifaddrs.h>
#include <net/if.h>

import Networking.PublicProxy;

namespace Mila::Tests::Networking
{
    using Mila::Networking::PublicProxy;

    namespace
    {
        /// Every address, for a test whose server is on loopback; the default check is tested beside it.
        bool anyAddress( std::span<const std::uint8_t> )
        {
            return true;
        }

        /// A connection to the proxy, as a command's client makes it.
        class ProxyClient
        {
        public:

            explicit ProxyClient( unsigned short port ) : socket_( socket( AF_INET, SOCK_STREAM, IPPROTO_TCP ) )
            {
                sockaddr_in address{};
                address.sin_family = AF_INET;
                address.sin_addr.s_addr = htonl( INADDR_LOOPBACK );
                address.sin_port = htons( port );
                connected_ = connect( socket_, reinterpret_cast<const sockaddr*>( &address ), sizeof( address ) ) == 0;

                timeval patience{ 10, 0 };
                setsockopt( socket_, SOL_SOCKET, SO_RCVTIMEO, &patience, sizeof( patience ) );
            }

            ~ProxyClient()
            {
                closeSocket( socket_ );
            }

            ProxyClient( const ProxyClient& ) = delete;
            ProxyClient& operator=( const ProxyClient& ) = delete;

            [[nodiscard]] bool connected() const noexcept
            {
                return connected_;
            }

            void send( std::string_view bytes ) const
            {
                ::send( socket_, bytes.data(), bytes.size(), 0 );
            }

            /// What comes back up to the end of the headers.
            [[nodiscard]] std::string head() const
            {
                std::string text;
                char character = 0;

                while ( !text.ends_with( "\r\n\r\n" ) && recv( socket_, &character, 1, 0 ) == 1 )
                {
                    text.push_back( character );
                }

                return text;
            }

            /// What comes back until the other side closes.
            [[nodiscard]] std::string rest() const
            {
                std::string text;
                char buffer[ 4096 ];

                for ( ssize_t count = recv( socket_, buffer, sizeof( buffer ), 0 ); count > 0; count = recv( socket_, buffer, sizeof( buffer ), 0 ) )
                {
                    text.append( buffer, static_cast<std::size_t>( count ) );
                }

                return text;
            }

        private:

            Socket socket_;
            bool connected_{ false };
        };
    }

    TEST( PublicProxyTest, ATunnelToAnAllowedAddressCarriesBytesBothWaysBesideOneRefused )
    {
        LoopbackServer server;
        const std::string connect = std::format( "CONNECT 127.0.0.1:{} HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n", server.port() );

        const PublicProxy open( anyAddress );
        const ProxyClient through( open.port() );
        ASSERT_TRUE( through.connected() );
        through.send( connect );
        EXPECT_TRUE( through.head().starts_with( "HTTP/1.1 200" ) );
        through.send( "GET / HTTP/1.1\r\nHost: x\r\n\r\n" );
        EXPECT_TRUE( through.rest().ends_with( "ok" ) );
        EXPECT_EQ( server.connections(), 1 );
        EXPECT_TRUE( open.refused().empty() );

        const PublicProxy public_only;
        const ProxyClient refused( public_only.port() );
        refused.send( connect );
        EXPECT_TRUE( refused.rest().starts_with( "HTTP/1.1 403" ) );
        EXPECT_EQ( server.connections(), 1 ) << "the loopback server was reached";
        EXPECT_EQ( public_only.refused(), std::vector<std::string>{ "127.0.0.1" } );
    }

    // The name is resolved by the proxy and the address it resolves to is what is checked.
    TEST( PublicProxyTest, ANameAndEveryFormThatLeadsToThisMachineIsRefused )
    {
        LoopbackServer server;
        const PublicProxy proxy;

        for ( const std::string_view host : { "localhost", "[::1]", "[::ffff:127.0.0.1]", "0.0.0.0", "2130706433", "127.1" } )
        {
            const ProxyClient client( proxy.port() );
            client.send( std::format( "CONNECT {}:{} HTTP/1.1\r\n\r\n", host, server.port() ) );
            EXPECT_FALSE( client.head().starts_with( "HTTP/1.1 200" ) ) << host;
        }

        EXPECT_EQ( server.connections(), 0 );
        EXPECT_EQ( std::ranges::count( proxy.refused(), "localhost" ), 1 );
    }

    TEST( PublicProxyTest, APlainRequestIsSentOnInItsOwnFormWithoutTheProxysHeaders )
    {
        LoopbackServer server;
        const PublicProxy proxy( anyAddress );
        const ProxyClient client( proxy.port() );

        client.send( std::format( "GET http://127.0.0.1:{}/a/page?q=1 HTTP/1.1\r\nHost: 127.0.0.1\r\nX-Kept: yes\r\n"
            "Proxy-Authorization: secret\r\nProxy-Connection: keep-alive\r\nConnection: keep-alive\r\n\r\n", server.port() ) );
        EXPECT_TRUE( client.rest().ends_with( "ok" ) );

        const std::string request = server.lastRequest();
        EXPECT_TRUE( request.starts_with( "GET /a/page?q=1 HTTP/1.1\r\n" ) ) << request;
        EXPECT_NE( request.find( "X-Kept: yes" ), std::string::npos ) << request;
        EXPECT_EQ( request.find( "Proxy-" ), std::string::npos ) << request;
        EXPECT_EQ( request.find( "keep-alive" ), std::string::npos ) << "a second request on the connection could go unchecked";
    }

    TEST( PublicProxyTest, ARequestItDoesNotReadIsAnsweredBesideAHostThatIsNotThere )
    {
        const PublicProxy proxy( anyAddress );

        for ( const std::string_view request : { "nonsense\r\n\r\n", "GET /local HTTP/1.1\r\n\r\n", "GET ftp://a/b HTTP/1.1\r\n\r\n",
            "CONNECT a:0 HTTP/1.1\r\n\r\n", "CONNECT a:99999 HTTP/1.1\r\n\r\n", "CONNECT [::1 HTTP/1.1\r\n\r\n", "CONNECT :443 HTTP/1.1\r\n\r\n" } )
        {
            const ProxyClient client( proxy.port() );
            client.send( request );
            EXPECT_TRUE( client.rest().starts_with( "HTTP/1.1 400" ) ) << request;
        }

        const ProxyClient missing( proxy.port() );
        missing.send( "CONNECT no-such-host.invalid:443 HTTP/1.1\r\n\r\n" );
        EXPECT_TRUE( missing.rest().starts_with( "HTTP/1.1 502" ) );
        EXPECT_TRUE( proxy.refused().empty() ) << "a host that is not there was not refused";
    }

    // Other devices on the person's network must not find it: it listens on this machine's loopback address alone.
    TEST( PublicProxyTest, ItIsReachedOnLoopbackBesideThisMachinesNetworkAddressRefused )
    {
        ifaddrs* interfaces = nullptr;
        ASSERT_EQ( getifaddrs( &interfaces ), 0 );
        std::optional<sockaddr_in> own;

        for ( const ifaddrs* each = interfaces; each != nullptr && !own; each = each->ifa_next )
        {
            if ( each->ifa_addr != nullptr && each->ifa_addr->sa_family == AF_INET && ( each->ifa_flags & IFF_LOOPBACK ) == 0
                && ( each->ifa_flags & IFF_UP ) != 0 )
            {
                own = *reinterpret_cast<const sockaddr_in*>( each->ifa_addr );
            }
        }

        freeifaddrs( interfaces );

        if ( !own )
        {
            GTEST_SKIP() << "this machine has no network address of its own";
        }

        const PublicProxy proxy;
        EXPECT_TRUE( ProxyClient( proxy.port() ).connected() );

        own->sin_port = htons( proxy.port() );
        const Socket outside = socket( AF_INET, SOCK_STREAM, IPPROTO_TCP );
        EXPECT_NE( connect( outside, reinterpret_cast<const sockaddr*>( &*own ), sizeof( *own ) ), 0 ) << "the network reached the proxy";
        closeSocket( outside );
    }

    TEST( PublicProxyTest, ItEndsWithAConnectionStillOpen )
    {
        auto proxy = std::make_optional<PublicProxy>( anyAddress );
        const ProxyClient idle( proxy->port() );
        idle.send( "CONNECT 127.0.0.1" );

        const auto began = std::chrono::steady_clock::now();
        proxy.reset();
        EXPECT_LT( std::chrono::steady_clock::now() - began, std::chrono::seconds( 2 ) );
    }
}
