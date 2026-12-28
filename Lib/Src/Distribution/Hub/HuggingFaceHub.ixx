/**
 * @file HuggingFaceHub.ixx
 * @brief The HuggingFace implementation of IModelHub, and its token discovery.
 *
 * The only place in the library that names a huggingface.co URL, and **always compiled**: URL
 * shapes, the token file, the listing quirks and the meaning of a 403 are knowledge, not
 * transport. It performs no I/O of its own -- an IHttpTransport does that -- so a build with
 * no libcurl still knows everything about HuggingFace and needs only bytes from elsewhere.
 * See Specifications/Distribution/ModelDistribution.md.
 */

export module Distribution.HuggingFaceHub;

import std;
import nlohmann.json;
import Distribution.Environment;
import Distribution.ModelCoordinate;
import Distribution.ModelStore;
import Distribution.ModelHub;
import Distribution.LocalDirectoryHub;
import Networking.HttpTransport;
import Networking.HttpClient;
import Networking.HttpTransportBackend;

namespace Mila::Distribution
{
    using Mila::Networking::HttpClient;
    using Mila::Networking::HttpRequest;
    using Mila::Networking::HttpResult;
    using Mila::Networking::HttpStatus;
    using Mila::Networking::IHttpTransport;
    using Mila::Networking::ProgressCallback;
    using Mila::Networking::SinkCallback;
    using Mila::Networking::makeDefaultHttpTransport;

    /**
     * @brief HuggingFace token, or empty for anonymous access.
     *
     * First match wins: MILA_HF_TOKEN, HF_TOKEN, then the file huggingface-cli login writes.
     * Gemma 4 is Apache 2.0 and needs none of this; Llama 3.1 and 3.2 are gated and do.
     */
    export std::string discoverHuggingFaceToken()
    {
        for ( const char* name : { "MILA_HF_TOKEN", "HF_TOKEN" } )
        {
            if ( const auto value = readEnvironmentVariable( name ) )
            {
                return *value;
            }
        }

        std::filesystem::path home;

        if ( const auto user_profile = readEnvironmentPath( "USERPROFILE" ) )
        {
            home = *user_profile;
        }
        else if ( const auto home_variable = readEnvironmentPath( "HOME" ) )
        {
            home = *home_variable;
        }

        if ( home.empty() )
        {
            return {};
        }

        std::ifstream file( home / ".cache" / "huggingface" / "token", std::ios::binary );

        if ( !file.is_open() )
        {
            return {};
        }

        std::string token;
        char buffer[ 512 ];

        for ( ;; )
        {
            file.read( buffer, sizeof( buffer ) );

            const auto read = static_cast<std::size_t>( file.gcount() );

            if ( read == 0 )
            {
                break;
            }

            token.append( buffer, read );
        }

        while ( !token.empty() &&
            ( token.back() == '\n' || token.back() == '\r' || token.back() == ' ' ) )
        {
            token.pop_back();
        }

        return token;
    }

    /**
     * @brief Parse a HuggingFace models listing.
     *
     * Exposed so the shape can be tested against a recorded response rather than a live one.
     * Repositories that publish no mila.json are dropped: an owner may hold models this
     * runtime cannot load, and reporting them as available would be a lie.
     */
    export std::vector<HubModel> parseHuggingFaceListing( const std::string& body )
    {
        nlohmann::json json = nlohmann::json::parse( body, nullptr, false );

        std::vector<HubModel> models;

        if ( json.is_discarded() || !json.is_array() )
        {
            return models;
        }

        for ( const auto& entry : json )
        {
            if ( !entry.is_object() )
            {
                continue;
            }

            const std::string id = entry.value( "id", std::string{} );
            const auto slash = id.find( '/' );

            if ( slash == std::string::npos )
            {
                continue;
            }

            HubModel model;
            model.owner = id.substr( 0, slash );
            model.repository = id.substr( slash + 1 );
            model.revision = entry.value( "sha", std::string{} );
            model.last_modified = entry.value( "lastModified", std::string{} );
            model.library = entry.value( "library_name", std::string{} );

            // Absent on a public repository, and a string ("auto"/"manual") rather than a bool
            // when the repository is behind terms.
            if ( entry.contains( "gated" ) )
            {
                const auto& gated = entry[ "gated" ];

                model.gated = gated.is_boolean() ? gated.get<bool>() : !gated.is_null();
            }

            if ( entry.contains( "tags" ) && entry[ "tags" ].is_array() )
            {
                for ( const auto& tag : entry[ "tags" ] )
                {
                    if ( tag.is_string() )
                    {
                        model.tags.push_back( tag.get<std::string>() );
                    }
                }
            }

            if ( entry.contains( "siblings" ) && entry[ "siblings" ].is_array() )
            {
                for ( const auto& sibling : entry[ "siblings" ] )
                {
                    if ( sibling.is_object() && sibling.contains( "rfilename" ) )
                    {
                        model.files.push_back( sibling[ "rfilename" ].get<std::string>() );
                    }
                }
            }

            if ( !model.hasManifest() )
            {
                continue;
            }

            models.push_back( std::move( model ) );
        }

        return models;
    }

    /**
     * @brief Parse a HuggingFace repository's refs, keeping its tags.
     *
     * Exposed as parseHuggingFaceListing is. A body of any other shape has no tags.
     */
    export std::vector<HubTag> parseHuggingFaceTags( const std::string& body )
    {
        const nlohmann::json json = nlohmann::json::parse( body, nullptr, false );

        std::vector<HubTag> tags;

        if ( json.is_discarded() || !json.is_object() || !json.contains( "tags" ) || !json[ "tags" ].is_array() )
        {
            return tags;
        }

        for ( const auto& entry : json[ "tags" ] )
        {
            if ( entry.is_object() )
            {
                tags.push_back( { entry.value( "name", std::string{} ), entry.value( "targetCommit", std::string{} ) } );
            }
        }

        return tags;
    }

    /**
     * @brief Parse the commit out of a HuggingFace repository's description at a revision.
     *
     * Exposed as parseHuggingFaceListing is. Empty for a body of any other shape.
     */
    export std::string parseHuggingFaceCommit( const std::string& body )
    {
        const nlohmann::json json = nlohmann::json::parse( body, nullptr, false );

        if ( !json.is_object() || !json.contains( "sha" ) || !json[ "sha" ].is_string() )
        {
            return {};
        }

        return json[ "sha" ].get<std::string>();
    }

    /**
     * @brief The HuggingFace hub.
     *
     * The only class in the library that names a huggingface.co URL. It composes an HttpClient
     * rather than a transport: redirects, the cross-host token rule and the Range protocol are
     * the client's business, and this class should no more reimplement them than it should
     * open a socket.
     */
    export class HuggingFaceHub : public IModelHub
    {
    public:

        explicit HuggingFaceHub(
            std::shared_ptr<const IHttpTransport> transport,
            std::string token = discoverHuggingFaceToken(),
            ProgressCallback progress = {} )
            : client_( std::move( transport ) ),
              token_( std::move( token ) ),
              progress_( std::move( progress ) )
        {}

        std::string name() const override { return "huggingface"; }

        std::vector<HubModel> listModels( const std::string& owner ) const override
        {
            // full=true is what makes one request enough: it adds gated, sha and siblings, so a
            // complete listing needs no per-repository follow-up.
            return parseHuggingFaceListing( fetchText( std::format(
                "https://huggingface.co/api/models?author={}&full=true", owner ) ) );
        }

        std::string resolveRevision( const ModelCoordinate& coordinate ) const override
        {
            if ( isCommit( coordinate.revision ) )
            {
                return coordinate.revision;
            }

            // A branch such as refs/pr/1 is one segment of this path.
            std::string revision;

            for ( const char character : coordinate.revision )
            {
                revision += character == '/' ? std::string( "%2F" ) : std::string( 1, character );
            }

            const std::string url = std::format( "https://huggingface.co/api/models/{}/{}/revision/{}",
                coordinate.organization, coordinate.repository, revision );
            const std::string commit = parseHuggingFaceCommit( fetchText( url ) );

            if ( commit.empty() )
            {
                throw std::runtime_error( std::format( "{}: the answer names no commit", url ) );
            }

            return commit;
        }

        std::string fetchManifest( const ModelCoordinate& coordinate ) const override
        {
            return fetchText( fileUrl( coordinate, "mila.json" ) );
        }

        std::vector<HubTag> listTags( const ModelCoordinate& coordinate ) const override
        {
            return parseHuggingFaceTags( fetchText( std::format(
                "https://huggingface.co/api/models/{}/{}/refs", coordinate.organization, coordinate.repository ) ) );
        }

        FetchReport fetchFile(
            const ModelCoordinate& coordinate,
            const std::string& path,
            std::uint64_t resume_from,
            const std::function<bool( const char*, std::size_t )>& sink ) const override
        {
            HttpRequest request;
            request.url = fileUrl( coordinate, path );
            request.token = token_;
            request.resume_from = resume_from;

            const HttpResult result = client_.fetch( request, sink, progress_ );

            if ( result.status == HttpStatus::Ok )
            {
                return { FetchOutcome::Complete, {} };
            }

            if ( result.status == HttpStatus::RangeIgnored )
            {
                return { FetchOutcome::RangeIgnored, result.message };
            }

            if ( result.status == HttpStatus::RangeNotSatisfiable )
            {
                return { FetchOutcome::RangeNotSatisfiable, result.message };
            }

            return { FetchOutcome::Failed,
                std::format( "{} ({})", result.message, toString( result.status ) ) };
        }

        std::string fetchFilePart(
            const ModelCoordinate& coordinate,
            const std::string& path,
            std::uint64_t first,
            std::uint64_t count ) const override
        {
            if ( count == 0 )
            {
                return {};
            }

            HttpRequest request;
            request.url = fileUrl( coordinate, path );
            request.token = token_;
            request.resume_from = first;
            request.last_byte = first + count - 1;

            std::string body;
            const HttpResult result = client_.fetchString( request, body );

            if ( !result.ok() )
            {
                throw std::runtime_error( std::format( "{}: bytes {} to {}: {} ({})", request.url, first,
                    *request.last_byte, result.message, toString( result.status ) ) );
            }

            if ( body.size() != count )
            {
                throw std::runtime_error( std::format( "{}: asked for {} bytes from {} and received {}",
                    request.url, count, first, body.size() ) );
            }

            return body;
        }

    private:

        static bool isCommit( std::string_view revision )
        {
            return revision.size() == 40
                && std::ranges::all_of( revision, []( char character )
                    {
                        return ( character >= '0' && character <= '9' ) || ( character >= 'a' && character <= 'f' );
                    } );
        }

        static std::string fileUrl( const ModelCoordinate& coordinate, const std::string& path )
        {
            return std::format( "https://huggingface.co/{}/{}/resolve/{}/{}",
                coordinate.organization, coordinate.repository, coordinate.revision, path );
        }

        /**
         * @brief GET a small document, mapping the two authentication failures apart.
         *
         * A 401 and a 403 need different messages -- one means "get a token", the other means
         * "accept the terms" -- and conflating them wastes an afternoon. A 401 to a request
         * that sent no token is also how HuggingFace answers a repository that does not exist,
         * since it hides existence from anonymous callers, so that message leads with the name.
         */
        std::string fetchText( const std::string& url ) const
        {
            HttpRequest request;
            request.url = url;
            request.token = token_;

            std::string body;
            const HttpResult result = client_.fetchString( request, body );

            if ( result.ok() )
            {
                return body;
            }

            if ( result.status == HttpStatus::Unauthorized && token_.empty() )
            {
                throw std::runtime_error( std::format(
                    "{}: not found, or the repository is private. Check the model name; a "
                    "private repository needs a token -- set HF_TOKEN, or run "
                    "'huggingface-cli login'.", url ) );
            }

            if ( result.status == HttpStatus::Unauthorized )
            {
                throw std::runtime_error( std::format(
                    "{}: no valid HuggingFace token. Set HF_TOKEN, or run "
                    "'huggingface-cli login'.", url ) );
            }

            if ( result.status == HttpStatus::Forbidden )
            {
                throw std::runtime_error( std::format(
                    "{}: the token is valid but this repository's terms have not been "
                    "accepted. Open the model page on huggingface.co and accept them.", url ) );
            }

            // The final URL, not the requested one: after a redirect they differ, and naming
            // the requested one hides which hop actually failed.
            const std::string& failed_at = result.final_url.empty() ? url : result.final_url;

            throw std::runtime_error( std::format( "{}: {}", failed_at, result.message ) );
        }

        HttpClient client_;
        std::string token_;
        ProgressCallback progress_;
    };

    /**
     * @brief The hub a consumer gets when it does not care how the bytes arrive.
     *
     * HuggingFace over whichever transport this build was compiled with. In a build without
     * libcurl the hub still knows every URL and rule -- what it gets back is a transport that
     * refuses, so the failure names the missing dependency rather than a network error.
     *
     * With MILA_HUB_DIRECTORY set, a folder of packages stands in for HuggingFace instead
     * (LocalDirectoryHub), for every program that asks here.
     */
    export std::unique_ptr<IModelHub> makeDefaultModelHub( ProgressCallback progress = {} )
    {
        if ( const auto directory = readEnvironmentPath( kHubDirectoryVariable ) )
        {
            return std::make_unique<LocalDirectoryHub>( *directory, std::move( progress ) );
        }

        return std::make_unique<HuggingFaceHub>(
            makeDefaultHttpTransport(), discoverHuggingFaceToken(), std::move( progress ) );
    }

    /**
     * @brief The default hub, sending no token even when one is on this computer.
     *
     * For a program that must not tie a person's requests to their account unasked. A gated repository is then
     * refused, as it is to anyone who is not signed in.
     */
    export std::unique_ptr<IModelHub> makeAnonymousModelHub( ProgressCallback progress = {} )
    {
        if ( const auto directory = readEnvironmentPath( kHubDirectoryVariable ) )
        {
            return std::make_unique<LocalDirectoryHub>( *directory, std::move( progress ) );
        }

        return std::make_unique<HuggingFaceHub>( makeDefaultHttpTransport(), std::string{}, std::move( progress ) );
    }
}
