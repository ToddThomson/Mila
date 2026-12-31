/**
 * @file ProjectStore.cpp
 * @brief The bodies of ProjectStore's members; the interface is Assistant.ProjectStore.ixx.
 */

module Assistant.ProjectStore;

import std;
import nlohmann.json;
import Assistant.Journal;
import Assistant.StoreFile;

namespace Mila::Assistant
{
    namespace
    {
        constexpr std::string_view kRecordName = "project.json";
        constexpr std::string_view kHistoryName = "history.jsonl";
        constexpr std::string_view kUnderstandingName = "understanding.json";
        constexpr std::string_view kSuggestionName = "suggested.json";

        nlohmann::json noUnderstanding()
        {
            return { { "v", 2 }, { "current", nullptr }, { "marked", nullptr } };
        }

        /// ISO 8601 in UTC to the millisecond, as every entry's time is written.
        std::string now()
        {
            return std::format( "{:%Y-%m-%dT%H:%M:%S}Z", std::chrono::floor<std::chrono::milliseconds>( std::chrono::system_clock::now() ) );
        }
    }

    ProjectStore::ProjectStore( std::filesystem::path directory )
        : directory_( std::move( directory ) )
    {
    }

    std::string ProjectStore::newIdentifier() const
    {
        return newStoreIdentifier( "project" );
    }

    std::vector<nlohmann::json> ProjectStore::list() const
    {
        std::vector<nlohmann::json> projects;
        std::error_code missing;

        if ( !std::filesystem::is_directory( directory_, missing ) )
        {
            return projects;
        }

        for ( const auto& entry : std::filesystem::directory_iterator( directory_, missing ) )
        {
            const std::string id = entry.path().filename().string();

            if ( !isStoreIdentifier( id ) )
            {
                continue;
            }

            if ( std::optional<nlohmann::json> project = load( id ) )
            {
                projects.push_back( std::move( *project ) );
            }
        }

        // ISO 8601 in UTC sorts as text.
        std::ranges::sort( projects, []( const nlohmann::json& left, const nlohmann::json& right )
            {
                return left.value( "updated", std::string{} ) > right.value( "updated", std::string{} );
            } );

        return projects;
    }

    std::optional<nlohmann::json> ProjectStore::load( const std::string& id ) const
    {
        if ( !isStoreIdentifier( id ) )
        {
            return std::nullopt;
        }

        std::optional<nlohmann::json> project = readStoreObject( folderOf( id ) / kRecordName );

        // The record is a snapshot of the journal, so a lost one is rebuilt from it (AssistantWorkspaceNodes.md 4).
        if ( !project.has_value() )
        {
            project = projectFromJournal( readStoreLines( folderOf( id ) / kHistoryName ) );
        }

        // A record that names another id is not this project's.
        if ( !project.has_value() || project->value( "id", std::string{} ) != id )
        {
            return std::nullopt;
        }

        // A project stored before it had one root takes its first folder as it, at its access, and lets the rest go
        // (AssistantProjects.md 2.4); the next save writes it so. No released Mila wrote a project.
        if ( !project->contains( "root" ) )
        {
            const nlohmann::json folders = project->value( "folders", nlohmann::json::array() );
            nlohmann::json root = nullptr;

            if ( folders.is_array() && !folders.empty() && folders[ 0 ].is_object() && folders[ 0 ].contains( "path" )
                && folders[ 0 ][ "path" ].is_string() )
            {
                root = { { "path", folders[ 0 ][ "path" ] },
                    { "access", folders[ 0 ].value( "access", std::string( "read" ) ) == "read_write" ? "read_write" : "read" } };
            }

            ( *project )[ "root" ] = std::move( root );
        }

        project->erase( "folders" );

        return project;
    }

    void ProjectStore::save( const nlohmann::json& project ) const
    {
        const std::string id = project.value( "id", std::string{} );

        if ( !isStoreIdentifier( id ) )
        {
            throw std::runtime_error( std::format( "'{}' is not a project id this store gives", id ) );
        }

        writeStoreFile( folderOf( id ) / kRecordName, project.dump( 2 ) + "\n" );
    }

    bool ProjectStore::remove( const std::string& id ) const
    {
        if ( !isStoreIdentifier( id ) )
        {
            return false;
        }

        std::error_code failed;

        return std::filesystem::remove_all( folderOf( id ), failed ) > 0;
    }

    bool ProjectStore::alignJournal( const std::string& id ) const
    {
        const Journal journal = history( id );
        journal.upgrade();

        const std::optional<nlohmann::json> record = load( id );

        if ( !record.has_value() || projectFromJournal( journal.read() ) == record )
        {
            return false;
        }

        nlohmann::json entry = { { "time", now() }, { "kind", "project.recorded" }, { "project", id }, { "record", *record } };
        completeAsAppFact( entry );
        journal.append( entry );

        return true;
    }

    Journal ProjectStore::history( const std::string& id ) const
    {
        if ( !isStoreIdentifier( id ) )
        {
            throw std::invalid_argument( std::format( "'{}' is not a project id this store gives", id ) );
        }

        return Journal( folderOf( id ) / kHistoryName );
    }

    nlohmann::json ProjectStore::understanding( const std::string& id ) const
    {
        if ( !load( id ).has_value() )
        {
            return noUnderstanding();
        }

        std::optional<nlohmann::json> stored = readStoreObject( folderOf( id ) / kUnderstandingName );

        if ( !stored.has_value() )
        {
            return noUnderstanding();
        }

        for ( const char* where : { "current", "marked" } )
        {
            if ( !stored->contains( where ) || !( *stored )[ where ].is_object() )
            {
                ( *stored )[ where ] = nullptr;
            }
        }

        return *stored;
    }

    void ProjectStore::saveUnderstanding( const std::string& id, const nlohmann::json& understanding ) const
    {
        // A project deleted meanwhile is not brought back by its note.
        if ( !load( id ).has_value() )
        {
            throw std::runtime_error( std::format( "'{}' names no stored project", id ) );
        }

        writeStoreFile( folderOf( id ) / kUnderstandingName, understanding.dump( 2 ) + "\n" );
    }

    nlohmann::json ProjectStore::suggestion( const std::string& id ) const
    {
        if ( !load( id ).has_value() )
        {
            return nullptr;
        }

        std::optional<nlohmann::json> stored = readStoreObject( folderOf( id ) / kSuggestionName );

        return stored.has_value() ? *stored : nlohmann::json( nullptr );
    }

    void ProjectStore::saveSuggestion( const std::string& id, const nlohmann::json& suggestion ) const
    {
        if ( !load( id ).has_value() )
        {
            throw std::runtime_error( std::format( "'{}' names no stored project", id ) );
        }

        if ( suggestion.is_object() )
        {
            writeStoreFile( folderOf( id ) / kSuggestionName, suggestion.dump( 2 ) + "\n" );

            return;
        }

        std::error_code failed;
        std::filesystem::remove( folderOf( id ) / kSuggestionName, failed );

        if ( failed )
        {
            throw std::runtime_error( std::format( "the suggested instructions of '{}' could not be removed: {}", id, failed.message() ) );
        }
    }

    std::filesystem::path ProjectStore::folderOf( const std::string& id ) const
    {
        return directory_ / id;
    }

    std::optional<nlohmann::json> projectFromJournal( const std::vector<nlohmann::json>& entries )
    {
        std::optional<nlohmann::json> record;

        for ( const nlohmann::json& entry : entries )
        {
            if ( entry.contains( "record" ) && entry[ "record" ].is_object() )
            {
                record = entry[ "record" ];

                continue;
            }

            if ( !record.has_value() )
            {
                continue;
            }

            if ( entry.contains( "changes" ) && entry[ "changes" ].is_object() )
            {
                const nlohmann::json& changes = entry[ "changes" ];

                for ( auto field = changes.begin(); field != changes.end(); ++field )
                {
                    ( *record )[ field.key() ] = field.value();
                }
            }

            if ( entry.contains( "removed" ) && entry[ "removed" ].is_array() )
            {
                for ( const nlohmann::json& field : entry[ "removed" ] )
                {
                    if ( field.is_string() )
                    {
                        record->erase( field.get<std::string>() );
                    }
                }
            }
        }

        return record;
    }

    nlohmann::json recordChanges( const nlohmann::json& before, const nlohmann::json& after )
    {
        nlohmann::json changes = nlohmann::json::object();
        nlohmann::json removed = nlohmann::json::array();

        for ( auto field = after.begin(); field != after.end(); ++field )
        {
            if ( !before.contains( field.key() ) || before[ field.key() ] != field.value() )
            {
                changes[ field.key() ] = field.value();
            }
        }

        for ( auto field = before.begin(); field != before.end(); ++field )
        {
            if ( !after.contains( field.key() ) )
            {
                removed.push_back( field.key() );
            }
        }

        nlohmann::json held = nlohmann::json::object();

        if ( !changes.empty() )
        {
            held[ "changes" ] = std::move( changes );
        }

        if ( !removed.empty() )
        {
            held[ "removed" ] = std::move( removed );
        }

        return held;
    }
}
