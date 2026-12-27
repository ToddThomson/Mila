/**
 * @file MilaFolder.cpp
 * @brief A project's `.mila`: made, kept from programs, and removed with a folder nothing was put in.
 */

module Assistant.MilaFolder;

import std;

namespace Mila::Assistant
{
    namespace fs = std::filesystem;

    namespace
    {
        constexpr std::string_view kIgnoreName = ".gitignore";

        fs::file_type typeOf( const fs::path& path )
        {
            std::error_code error;

            return fs::symlink_status( path, error ).type();
        }

        /// The names in a folder; nothing when it cannot be read.
        std::optional<std::vector<fs::path>> namesIn( const fs::path& folder )
        {
            std::vector<fs::path> names;
            std::error_code error;
            fs::directory_iterator entry( folder, error );

            for ( const fs::directory_iterator end; !error && entry != end; entry.increment( error ) )
            {
                names.push_back( entry->path().filename() );
            }

            return error ? std::nullopt : std::optional( std::move( names ) );
        }

        void requireOwnFolder( const fs::path& mila )
        {
            // A link would put Mila's folder, and what is kept from programs, somewhere else.
            if ( typeOf( mila ) != fs::file_type::directory )
            {
                throw std::runtime_error( "its '.mila' is not a folder of its own" );
            }
        }
    }

    fs::path MilaFolder::make( const fs::path& root )
    {
        std::error_code error;

        if ( !fs::is_directory( root, error ) )
        {
            throw std::invalid_argument( "the project's folder is not there" );
        }

        const fs::path mila = root / kName;

        if ( typeOf( mila ) == fs::file_type::not_found && !fs::create_directory( mila, error ) && error )
        {
            throw std::runtime_error( std::format( "its '.mila' folder could not be made: {}", error.message() ) );
        }

        requireOwnFolder( mila );

        if ( typeOf( mila / kIgnoreName ) == fs::file_type::not_found )
        {
            std::ofstream( mila / kIgnoreName, std::ios::binary ) << "*\n";
        }

        return mila;
    }

    std::vector<fs::path> MilaFolder::offLimits( const fs::path& root, bool may_change )
    {
        if ( may_change )
        {
            return { make( root ) };
        }

        if ( typeOf( root / kName ) == fs::file_type::not_found )
        {
            return {};
        }

        requireOwnFolder( root / kName );

        return { root / kName };
    }

    bool MilaFolder::isUnused( const fs::path& folder )
    {
        const auto names = namesIn( folder );

        if ( !names || names->empty() )
        {
            return names.has_value();
        }

        if ( names->size() > 1 || names->front() != fs::path( kName ) || typeOf( folder / kName ) != fs::file_type::directory )
        {
            return false;
        }

        const auto kept = namesIn( folder / kName );

        return kept && std::ranges::all_of( *kept, []( const fs::path& name )
            {
                return name == fs::path( kIgnoreName ) || name == fs::path( kPlanName );
            } );
    }

    bool MilaFolder::removeUnused( const fs::path& folder )
    {
        if ( !isUnused( folder ) || typeOf( folder / kName / kPlanName ) != fs::file_type::not_found )
        {
            return false;
        }

        // Each by its name, so a file put there since is never removed: its folder is then not empty, and stays.
        std::error_code error;
        fs::remove( folder / kName / kIgnoreName, error );
        fs::remove( folder / kName, error );

        return fs::remove( folder, error );
    }
}
