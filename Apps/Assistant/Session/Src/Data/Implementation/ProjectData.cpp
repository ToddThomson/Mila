/**
 * @file ProjectData.cpp
 * @brief A project's records, written whole and beside their final names, as the rest of the workspace's files are.
 */

module Assistant.ProjectData;

import std;
import nlohmann.json;
import Mila;
import Assistant.StoreFile;

namespace Mila::Assistant
{
    namespace
    {
        constexpr int kRecordFormat = 1;
        constexpr std::string_view kContentSuffix = ".content.json";

        std::string nowText()
        {
            return std::format( "{:%FT%TZ}", std::chrono::floor<std::chrono::seconds>( std::chrono::system_clock::now() ) );
        }
    }

    ProjectData::ProjectData( std::filesystem::path root )
        : records_( std::move( root ) / "Data" / "Records" )
    {
    }

    std::string ProjectData::recordId( std::string_view path )
    {
        return Mila::Distribution::sha256Hex( path.data(), path.size() ).substr( 0, 32 );
    }

    std::map<std::string, ProjectData::Source, std::less<>> ProjectData::held() const
    {
        std::map<std::string, Source, std::less<>> found;
        std::error_code error;

        for ( const std::filesystem::directory_entry& entry : std::filesystem::directory_iterator( records_, error ) )
        {
            const std::string name = entry.path().filename().string();

            if ( !name.ends_with( ".json" ) || name.ends_with( kContentSuffix ) )
            {
                continue;
            }

            const std::optional<nlohmann::json> record = readStoreObject( entry.path() );

            if ( !record.has_value() || record->value( "mila_record", 0 ) != kRecordFormat || !( *record )[ "original" ].is_object() )
            {
                continue;
            }

            const nlohmann::json& original = ( *record )[ "original" ];
            const nlohmann::json reader = record->value( "reader", nlohmann::json::object() );
            const std::string path = original.value( "path", std::string{} );

            // A record whose name is not its original's id was put there by hand, or is left from a rename: not ours.
            if ( path.empty() || name != recordId( path ) + ".json" )
            {
                continue;
            }

            found.insert_or_assign( path, Source{ path, original.value( "sha256", std::string{} ), original.value( "bytes", std::uintmax_t{ 0 } ),
                original.value( "modified", std::int64_t{ 0 } ), reader.value( "name", std::string{} ), reader.value( "version", 0 ) } );
        }

        return found;
    }

    void ProjectData::write( const Source& source, const nlohmann::ordered_json& labels, const nlohmann::json& made ) const
    {
        const std::string id = recordId( source.path );
        const auto field = [ & ]( const char* key, nlohmann::json otherwise )
            {
                const auto found = made.find( key );

                return found == made.end() ? otherwise : *found;
            };

        nlohmann::ordered_json record{
            { "mila_record", kRecordFormat },
            { "original", { { "path", source.path }, { "sha256", source.sha256 }, { "bytes", source.bytes }, { "modified", source.modified } } },
            { "reader", { { "name", source.reader }, { "version", source.version }, { "written_by", "Mila Assistant" } } },
            { "made", nowText() },
            { "labels", labels },
            { "kind", field( "kind", "unread" ) },
            { "title", field( "title", "" ) },
            { "when", field( "when", nullptr ) },
            { "summary", field( "summary", nlohmann::json::object() ) } };

        const nlohmann::json content = field( "content", nullptr );
        const std::filesystem::path content_file = records_ / ( id + std::string( kContentSuffix ) );

        // The content first, so a record never names content that is not there yet.
        if ( content.is_null() )
        {
            std::error_code ignored;
            std::filesystem::remove( content_file, ignored );
        }
        else
        {
            writeStoreFile( content_file, content.dump() );
        }

        record[ "content" ] = content.is_null() ? nlohmann::ordered_json( nullptr ) : nlohmann::ordered_json( id + std::string( kContentSuffix ) );
        writeStoreFile( records_ / ( id + ".json" ), record.dump( 2 ) );
    }

    void ProjectData::touch( std::string_view path, std::int64_t modified ) const
    {
        const std::filesystem::path file = records_ / ( recordId( path ) + ".json" );
        std::ifstream stream( file, std::ios::binary );
        nlohmann::ordered_json record = nlohmann::ordered_json::parse( stream, nullptr, false );

        if ( !record.is_object() || !record.contains( "original" ) || !record[ "original" ].is_object() )
        {
            return;
        }

        stream.close();
        record[ "original" ][ "modified" ] = modified;

        try
        {
            writeStoreFile( file, record.dump( 2 ) );
        }
        catch ( const std::runtime_error& )
        {
            // The record stays as it was: its original is read again next time, which only costs the reading.
        }
    }

    void ProjectData::remove( std::string_view path ) const
    {
        const std::string id = recordId( path );
        std::error_code ignored;

        std::filesystem::remove( records_ / ( id + ".json" ), ignored );
        std::filesystem::remove( records_ / ( id + std::string( kContentSuffix ) ), ignored );
    }
}
