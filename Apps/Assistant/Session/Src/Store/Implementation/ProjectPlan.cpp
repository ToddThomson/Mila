/**
 * @file ProjectPlan.cpp
 * @brief A project's plan read from and written to its `.mila`.
 */

module Assistant.ProjectPlan;

import std;
import nlohmann.json;
import Assistant.MilaFolder;
import Assistant.StoreFile;
import Assistant.TaskPlan;

namespace Mila::Assistant
{
    namespace fs = std::filesystem;

    namespace
    {
        // Twenty steps of a sentence each are a few kilobytes; a file past this is not a plan Mila wrote.
        constexpr std::uintmax_t kMostBytes = 1024 * 1024;

        /// The plan's file, when the project's `.mila` is a folder of its own and the file is a file.
        std::optional<fs::path> planFile( const fs::path& root )
        {
            std::error_code error;
            const fs::path mila = root / MilaFolder::kName;

            if ( fs::symlink_status( mila, error ).type() != fs::file_type::directory )
            {
                return std::nullopt;
            }

            fs::path file = mila / MilaFolder::kPlanName;

            if ( fs::symlink_status( file, error ).type() != fs::file_type::regular )
            {
                return std::nullopt;
            }

            return file;
        }

        std::string text( const nlohmann::json& stored, const char* name )
        {
            const nlohmann::json value = stored.value( name, nlohmann::json() );

            return value.is_string() ? value.get<std::string>() : std::string{};
        }
    }

    std::optional<ProjectPlan> ProjectPlan::read( const fs::path& root )
    {
        const std::optional<fs::path> file = planFile( root );
        std::error_code error;

        if ( !file || fs::file_size( *file, error ) > kMostBytes || error )
        {
            return std::nullopt;
        }

        const std::optional<nlohmann::json> stored = readStoreObject( *file );

        if ( !stored )
        {
            return std::nullopt;
        }

        ProjectPlan plan{ .id = text( *stored, "id" ), .made = text( *stored, "made" ), .updated = text( *stored, "updated" ),
            .conversation = text( *stored, "conversation" ) };

        // Taken to be from outside unless it says otherwise.
        const nlohmann::json exposed = stored->value( "exposed", nlohmann::json() );
        plan.exposed = !exposed.is_boolean() || exposed.get<bool>();
        plan.steps.restore( stored->value( "steps", nlohmann::json() ) );

        return plan.id.empty() || plan.steps.empty() ? std::nullopt : std::optional( std::move( plan ) );
    }

    void ProjectPlan::write( const fs::path& root ) const
    {
        if ( steps.empty() )
        {
            remove( root );

            return;
        }

        const nlohmann::json stored = { { "v", 1 }, { "id", id }, { "made", made }, { "updated", updated },
            { "conversation", conversation }, { "exposed", exposed }, { "steps", steps.toJson() } };

        writeStoreFile( MilaFolder::make( root ) / MilaFolder::kPlanName, stored.dump( 2 ) + "\n" );
    }

    bool ProjectPlan::remove( const fs::path& root )
    {
        const std::optional<fs::path> file = planFile( root );
        std::error_code error;

        return file && fs::remove( *file, error );
    }

    void ProjectPlan::move( const fs::path& from, const fs::path& to )
    {
        if ( const std::optional<ProjectPlan> plan = read( from ) )
        {
            plan->write( to );
            remove( from );
        }
    }
}
