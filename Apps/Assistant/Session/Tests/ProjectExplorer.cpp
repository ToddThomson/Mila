/**
 * @file ProjectExplorer.cpp
 * @brief The Project Explorer's session half (AssistantProjects.md 4): `.gitignore` patterns as git's documentation
 *        reads them, every path held inside its root, a folder listed folders first, the person's New folder and
 *        Rename, and the watch saying a change in an open folder.
 */

#include <gtest/gtest.h>
#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <filesystem>
#include <format>
#include <fstream>
#include <mutex>
#include <set>
#include <string>
#include <thread>
#include <vector>

import nlohmann.json;
import Assistant.IgnoreRules;
import Assistant.ProjectPrograms;
import Assistant.ProjectTree;
import Assistant.ProjectExplorer;

namespace Mila::Tests::Apps::Assistant
{
    using namespace Mila::Assistant;

    namespace
    {
        std::vector<std::string> names( const nlohmann::json& listed )
        {
            std::vector<std::string> found;

            for ( const nlohmann::json& entry : listed[ "entries" ] )
            {
                found.push_back( entry[ "name" ].get<std::string>() );
            }

            return found;
        }

        class ProjectExplorerTest : public ::testing::Test
        {
        protected:

            void SetUp() override
            {
                static int counter = 0;
                root_ = std::filesystem::temp_directory_path() / std::format( "mila_project_explorer_test_{}", counter++ );
                std::filesystem::remove_all( root_ );
                std::filesystem::create_directories( root_ );
            }

            void TearDown() override
            {
                std::error_code ignored;
                std::filesystem::remove_all( root_, ignored );
            }

            void write( const std::filesystem::path& relative, const char* text = "" ) const
            {
                std::filesystem::create_directories( ( root_ / relative ).parent_path() );
                std::ofstream( root_ / relative, std::ios::binary ) << text;
            }

            /// An explorer over this root, as `project:p`, that keeps what it sends.
            ProjectExplorer& explorer( bool writable = true )
            {
                explorer_ = std::make_unique<ProjectExplorer>( [this]( std::string_view type, nlohmann::ordered_json fields )
                    {
                        std::lock_guard<std::mutex> lock( mutex_ );
                        sent_.push_back( { std::string( type ), nlohmann::json::parse( fields.dump() ) } );
                        arrived_.notify_all();
                    }, [this]( const std::string& project, bool made, const std::string& name )
                    {
                        changed_.push_back( std::format( "{} {} {}", project, made ? "made" : "renamed", name ) );
                    } );
                explorer_->setRoots( { { "p", { root_, writable } } } );

                return *explorer_;
            }

            /// The last event of @p type sent, or null.
            nlohmann::json last( std::string_view type )
            {
                std::lock_guard<std::mutex> lock( mutex_ );

                for ( auto event = sent_.rbegin(); event != sent_.rend(); ++event )
                {
                    if ( event->first == type )
                    {
                        return event->second;
                    }
                }

                return nullptr;
            }

            /// Waits for an event of @p type, up to two seconds, and says whether one came.
            bool awaitEvent( std::string_view type )
            {
                std::unique_lock<std::mutex> lock( mutex_ );

                return arrived_.wait_for( lock, std::chrono::seconds( 2 ), [ & ]
                    {
                        return std::ranges::any_of( sent_, [ & ]( const auto& event ) { return event.first == type; } );
                    } );
            }

            void forget()
            {
                std::lock_guard<std::mutex> lock( mutex_ );
                sent_.clear();
            }

            std::filesystem::path root_;
            std::unique_ptr<ProjectExplorer> explorer_;

            // What the person changed, as the session is told of it.
            std::vector<std::string> changed_;
            std::mutex mutex_;
            std::condition_variable arrived_;
            std::vector<std::pair<std::string, nlohmann::json>> sent_;
        };
    }

    TEST( IgnorePatternsTest, StarsAndQuestionMarksStayWithinOnePartAndDoubleStarsCrossFolders )
    {
        EXPECT_TRUE( globMatches( "*.log", "build.log", false ) );
        EXPECT_FALSE( globMatches( "*.log", "logs/build.log", false ) );
        EXPECT_TRUE( globMatches( "doc/?.txt", "doc/a.txt", false ) );
        EXPECT_FALSE( globMatches( "doc/?.txt", "doc/ab.txt", false ) );
        EXPECT_TRUE( globMatches( "**/foo", "foo", false ) );
        EXPECT_TRUE( globMatches( "**/foo", "a/b/foo", false ) );
        EXPECT_TRUE( globMatches( "a/**/b", "a/b", false ) );
        EXPECT_TRUE( globMatches( "a/**/b", "a/x/y/b", false ) );
        EXPECT_TRUE( globMatches( "abc/**", "abc/d/e", false ) );
        EXPECT_TRUE( globMatches( "[a-c]at", "bat", false ) );
        EXPECT_FALSE( globMatches( "[!a-c]at", "bat", false ) );
        EXPECT_TRUE( globMatches( "\\#notes", "#notes", false ) );
        EXPECT_FALSE( globMatches( "Build", "build", false ) );
        EXPECT_TRUE( globMatches( "Build", "build", true ) );
    }

    TEST( IgnorePatternsTest, AGitignoreIsReadAsGitReadsIt )
    {
        IgnoreRules rules;
        rules.add( "# a comment\r\n*.o\n!keep.o\n/top.txt\nlogs/\ndoc/*.tmp\n\\!bang\nspace\\ \n", "" );

        EXPECT_TRUE( rules.ignores( "main.o", false ) );
        EXPECT_TRUE( rules.ignores( "src/main.o", false ) );
        EXPECT_FALSE( rules.ignores( "keep.o", false ) );
        EXPECT_TRUE( rules.ignores( "top.txt", false ) );
        EXPECT_FALSE( rules.ignores( "src/top.txt", false ) );
        EXPECT_TRUE( rules.ignores( "logs", true ) );
        EXPECT_FALSE( rules.ignores( "logs", false ) );
        EXPECT_TRUE( rules.ignores( "doc/a.tmp", false ) );
        EXPECT_FALSE( rules.ignores( "doc/sub/a.tmp", false ) );
        EXPECT_TRUE( rules.ignores( "!bang", false ) );
        EXPECT_TRUE( rules.ignores( "space ", false ) );
        EXPECT_FALSE( rules.ignores( "# a comment", false ) );

        // Inside an ignored folder nothing comes back, whatever a later rule says.
        rules.add( "!logs/keep.txt\n", "" );
        EXPECT_TRUE( rules.ignoresWithin( "logs/keep.txt", false ) );
    }

    TEST( IgnorePatternsTest, ADeeperGitignoreAppliesBelowItsFolderAndOverridesTheOneAbove )
    {
        IgnoreRules rules;
        rules.add( "*.txt\n", "" );
        rules.add( "!notes.txt\n", "docs" );

        EXPECT_TRUE( rules.ignores( "notes.txt", false ) );
        EXPECT_FALSE( rules.ignores( "docs/notes.txt", false ) );
        EXPECT_TRUE( rules.ignores( "docs/other.txt", false ) );
    }

    // Walk, 2026-12-07: Mila's .gitignore for Hello World App listed src/, its own source, and nothing said so.
    TEST_F( ProjectExplorerTest, TheFilesAWriteLeftIgnoredAreNamedOnceEach )
    {
        write( "src/main.cpp" );
        write( "CMakeLists.txt" );
        write( "build/hello.exe" );
        write( ".gitignore", "build/\nsrc/\n*.obj\n" );

        const std::vector<std::string> written{ "src/main.cpp", "CMakeLists.txt", ".\\src\\main.cpp", "./CMakeLists.txt", ".gitignore",
            "build/hello.exe" };

        EXPECT_EQ( ignoredOf( root_, written ), ( std::vector<std::string>{ "src/main.cpp", "build/hello.exe" } ) );

        write( ".gitignore", "build/\n*.obj\n" );
        EXPECT_EQ( ignoredOf( root_, written ), ( std::vector<std::string>{ "build/hello.exe" } ) );
    }

    TEST_F( ProjectExplorerTest, PathsStayInsideTheRoot )
    {
        write( "src/main.cpp" );
        std::filesystem::create_directories( root_ / ".git" );

        EXPECT_TRUE( pathInRoot( root_, "" ).has_value() );
        EXPECT_TRUE( pathInRoot( root_, "src/main.cpp" ).has_value() );
        EXPECT_TRUE( pathInRoot( root_, "src/new.cpp" ).has_value() );

        for ( const char* refused : { "../outside", "src/../../x", "/etc", "C:/Windows", "src\\main.cpp", "src//main.cpp", "./src",
            ".git/config", ".mila/History", "src/.MILA" } )
        {
            EXPECT_FALSE( pathInRoot( root_, refused ).has_value() ) << refused;
        }
    }

    TEST_F( ProjectExplorerTest, AFolderIsListedFoldersFirstWithTheIgnoredLeftOutUnlessAskedFor )
    {
        write( "zeta.txt" );
        write( "Alpha.md" );
        write( "src/main.cpp" );
        write( "build/out.o" );
        write( "debug.log" );
        write( ".gitignore", "*.log\n" );
        write( ".mila/History/HEAD" );
        write( ".git/HEAD" );
        std::filesystem::create_directories( root_ / "node_modules" );

        const nlohmann::json listed = listFolder( root_, "", false, 0 );

        EXPECT_TRUE( listed[ "problem" ].is_null() );
        EXPECT_EQ( names( listed ), ( std::vector<std::string>{ "src", ".gitignore", "Alpha.md", "zeta.txt" } ) );
        EXPECT_EQ( listed[ "entries" ][ 0 ][ "kind" ], "folder" );
        EXPECT_EQ( listed[ "total" ], 4 );

        const nlohmann::json all = listFolder( root_, "", true, 0 );

        EXPECT_EQ( names( all ), ( std::vector<std::string>{ "build", "node_modules", "src", ".gitignore", "Alpha.md", "debug.log", "zeta.txt" } ) );
        EXPECT_TRUE( all[ "entries" ][ 0 ][ "ignored" ].get<bool>() );

        // Inside an ignored folder, shown on request, everything is ignored too.
        const nlohmann::json inside = listFolder( root_, "build", true, 0 );

        ASSERT_EQ( inside[ "entries" ].size(), 1u );
        EXPECT_TRUE( inside[ "entries" ][ 0 ][ "ignored" ].get<bool>() );
        EXPECT_FALSE( listFolder( root_, "gone", false, 0 )[ "problem" ].is_null() );
        EXPECT_FALSE( listFolder( root_, ".git", true, 0 )[ "problem" ].is_null() );
    }

    TEST_F( ProjectExplorerTest, ALargeFolderIsSentInPages )
    {
        for ( std::size_t index = 0; index < kTreePage + 3; ++index )
        {
            write( std::format( "f{:04}.txt", index ) );
        }

        const nlohmann::json first = listFolder( root_, "", false, 0 );
        const nlohmann::json second = listFolder( root_, "", false, kTreePage );

        EXPECT_EQ( first[ "entries" ].size(), kTreePage );
        EXPECT_EQ( first[ "total" ], kTreePage + 3 );
        EXPECT_EQ( second[ "entries" ].size(), 3u );
        EXPECT_EQ( second[ "start" ], kTreePage );
    }

    TEST_F( ProjectExplorerTest, ANameIsOneNameEveryPlatformTakes )
    {
        EXPECT_FALSE( namingProblem( "notes" ).has_value() );
        EXPECT_FALSE( namingProblem( "Read me.md" ).has_value() );

        for ( const char* refused : { "", "a/b", "a\\b", ".", "..", ".git", ".Mila", "what?", "a:b", "trailing.", "trailing " } )
        {
            EXPECT_TRUE( namingProblem( refused ).has_value() ) << refused;
        }
    }

    TEST_F( ProjectExplorerTest, TheExplorerListsARootItHoldsAndNoOther )
    {
        write( "a.txt" );

        ProjectExplorer& shown = explorer();

        EXPECT_TRUE( shown.handle( { { "type", "project.tree" }, { "project", "p" }, { "path", "" } } ) );

        const nlohmann::json listed = last( "project.tree_listed" );

        ASSERT_TRUE( listed.is_object() );
        EXPECT_EQ( listed[ "project" ], "p" );
        EXPECT_EQ( names( listed ), ( std::vector<std::string>{ "a.txt" } ) );

        forget();
        EXPECT_TRUE( shown.handle( { { "type", "project.tree" }, { "project", "other" }, { "path", "" } } ) );
        EXPECT_TRUE( last( "project.tree_listed" ).is_null() );
        EXPECT_FALSE( shown.handle( { { "type", "turn.send" } } ) );
    }

    TEST_F( ProjectExplorerTest, ThePersonMakesAFolderAndRenamesInARootTheyMayChange )
    {
        write( "draft.txt" );

        ProjectExplorer& shown = explorer();

        shown.handle( { { "type", "project.file_action" }, { "project", "p" }, { "action", "new_folder" }, { "path", "" }, { "name", "notes" } } );
        EXPECT_TRUE( last( "project.file_done" )[ "problem" ].is_null() );
        EXPECT_TRUE( std::filesystem::is_directory( root_ / "notes" ) );

        shown.handle( { { "type", "project.file_action" }, { "project", "p" }, { "action", "rename" }, { "path", "draft.txt" }, { "name", "final.txt" } } );
        EXPECT_TRUE( last( "project.file_done" )[ "problem" ].is_null() );
        EXPECT_TRUE( std::filesystem::exists( root_ / "final.txt" ) );
        EXPECT_FALSE( std::filesystem::exists( root_ / "draft.txt" ) );

        // Nothing is overwritten, and nothing leaves the root.
        shown.handle( { { "type", "project.file_action" }, { "project", "p" }, { "action", "rename" }, { "path", "final.txt" }, { "name", "notes" } } );
        EXPECT_FALSE( last( "project.file_done" )[ "problem" ].is_null() );
        shown.handle( { { "type", "project.file_action" }, { "project", "p" }, { "action", "rename" }, { "path", "final.txt" }, { "name", "../x" } } );
        EXPECT_FALSE( last( "project.file_done" )[ "problem" ].is_null() );
        EXPECT_TRUE( std::filesystem::exists( root_ / "final.txt" ) );
        EXPECT_EQ( changed_, ( std::vector<std::string>{ "p made notes", "p renamed final.txt" } ) ) << "the session was told of what was not done";
    }

    TEST_F( ProjectExplorerTest, ARootHeldToReadIsNotChanged )
    {
        ProjectExplorer& shown = explorer( false );

        shown.handle( { { "type", "project.file_action" }, { "project", "p" }, { "action", "new_folder" }, { "path", "" }, { "name", "notes" } } );

        EXPECT_FALSE( last( "project.file_done" )[ "problem" ].is_null() );
        EXPECT_FALSE( std::filesystem::exists( root_ / "notes" ) );
    }

    TEST_F( ProjectExplorerTest, AFileOpensForTheDrawerAndIsShownInTheFileManager )
    {
        write( "notes.md", "# Notes\n" );

        ProjectExplorer& shown = explorer();

        shown.handle( { { "type", "project.file_open" }, { "project", "p" }, { "path", "notes.md" } } );

        const nlohmann::json loaded = last( "creation.loaded" );

        ASSERT_TRUE( loaded.is_object() );
        EXPECT_EQ( loaded[ "creation" ][ "kind" ], "root_file" );
        EXPECT_EQ( loaded[ "content" ], "# Notes\n" );
        EXPECT_EQ( loaded[ "content_kind" ], "markdown" );

        shown.handle( { { "type", "project.reveal" }, { "project", "p" }, { "path", "notes.md" } } );
        EXPECT_TRUE( last( "path.reveal" )[ "location" ].is_string() );
    }

    TEST_F( ProjectExplorerTest, AChangeInAnOpenFolderIsSaidWhileTheRootIsWatched )
    {
        std::filesystem::create_directories( root_ / "src" );

        ProjectExplorer& shown = explorer();

        shown.handle( { { "type", "project.watch" }, { "project", "p" }, { "folders", { "", "src" } } } );
        write( "src/new.cpp" );

        ASSERT_TRUE( awaitEvent( "project.tree_changed" ) );

        const nlohmann::json changed = last( "project.tree_changed" );

        EXPECT_EQ( changed[ "project" ], "p" );
        EXPECT_NE( std::ranges::find( changed[ "paths" ], nlohmann::json( "src" ) ), changed[ "paths" ].end() );

        // Not watched once nothing is open.
        shown.handle( { { "type", "project.watch" }, { "folders", nlohmann::json::array() } } );
        forget();
        write( "src/later.cpp" );
        EXPECT_FALSE( awaitEvent( "project.tree_changed" ) );
    }

    // Walk, 2026-12-07: Mila rewrote a .gitignore that had left out src/, and the tree stayed as it was.
    TEST_F( ProjectExplorerTest, AGitignoreRewrittenInPlaceReadsAgainEveryOpenFolderBelowIt )
    {
        write( "src/main.cpp" );
        write( ".gitignore", "build/\nsrc/\n" );

        ProjectExplorer& shown = explorer();

        shown.handle( { { "type", "project.watch" }, { "project", "p" }, { "folders", { "", "src" } } } );

        // Let the watch settle, so only the rewrite below is said.
        std::this_thread::sleep_for( std::chrono::milliseconds( 300 ) );
        forget();

        {
            std::ofstream rewritten( root_ / ".gitignore", std::ios::binary | std::ios::in | std::ios::out );
            rewritten << "build/\n#src/\n";
        }

        ASSERT_TRUE( awaitEvent( "project.tree_changed" ) );

        const nlohmann::json paths = last( "project.tree_changed" )[ "paths" ];

        EXPECT_NE( std::ranges::find( paths, nlohmann::json( "" ) ), paths.end() ) << paths.dump();
        EXPECT_NE( std::ranges::find( paths, nlohmann::json( "src" ) ), paths.end() ) << paths.dump();
    }

    namespace
    {
        /// A program as this computer runs one, named @p stem: a .exe on Windows, an executable ELF or Mach-O file elsewhere.
        std::string programName( std::string_view stem )
        {
#if defined( _WIN32 )
            return std::string( stem ) + ".exe";
#else
            return std::string( stem );
#endif
        }

        void makeProgram( const std::filesystem::path& file )
        {
            std::filesystem::create_directories( file.parent_path() );

            {
                std::ofstream out( file, std::ios::binary );
#if defined( __APPLE__ )
                out << "\xcf\xfa\xed\xfe" << std::string( 60, '\0' );
#else
                out << "\x7f" "ELF" << std::string( 60, '\0' );
#endif
            }

#if !defined( _WIN32 )
            std::filesystem::permissions( file, std::filesystem::perms::owner_all, std::filesystem::perm_options::add );
#endif
        }
    }

    // 2026-12-07: a project's programs listed for the person to run, built as a first try.
    TEST_F( ProjectExplorerTest, TheProgramsABuildMadeAreListedAndTheCompilersChecksAreNot )
    {
        makeProgram( root_ / "build" / programName( "hello" ) );
        makeProgram( root_ / "build" / "CMakeFiles" / "4.4.4" / "CompilerIdCXX" / programName( "CMakeCXXCompilerId" ) );
        makeProgram( root_ / ".git" / programName( "hook" ) );
        write( "src/main.cpp", "int main() {}" );
        write( "run.sh", "#!/bin/sh\necho hi\n" );

        const nlohmann::json programs = findPrograms( root_ );

        ASSERT_EQ( programs.size(), 1u ) << programs.dump();
        EXPECT_EQ( programs[ 0 ][ "path" ], "build/" + programName( "hello" ) );
        EXPECT_EQ( programs[ 0 ][ "name" ], programName( "hello" ) );
        EXPECT_TRUE( programs[ 0 ][ "built" ].get<std::string>().ends_with( "Z" ) );

        EXPECT_TRUE( isProgram( root_ / "build" / programName( "hello" ) ) );
        EXPECT_FALSE( isProgram( root_ / "src" / "main.cpp" ) );
        EXPECT_FALSE( isProgram( root_ / "run.sh" ) ) << "a script is not a program the terminal runs as one";
    }

    // 2026-12-07: the unguarded run was removed as insecure. A program Mila built runs only contained and
    // granted (AssistantProjects.md 4.6), so the explorer lists programs and runs none.
    TEST_F( ProjectExplorerTest, AProgramIsListedAndTheExplorerRunsNone )
    {
        makeProgram( root_ / "build" / programName( "hello" ) );

        ProjectExplorer& shown = explorer();

        shown.handle( { { "type", "project.programs" }, { "project", "p" } } );
        ASSERT_TRUE( awaitEvent( "project.programs_listed" ) );
        EXPECT_EQ( last( "project.programs_listed" )[ "programs" ].size(), 1u );

        forget();

        EXPECT_FALSE( shown.handle( { { "type", "project.run_program" }, { "project", "p" }, { "path", "build/" + programName( "hello" ) } } ) );
        EXPECT_TRUE( last( "program.run" ).is_null() );
    }

    TEST( IgnorePatternsTest, AChangeReadsAgainTheFolderThatListsItAndAGitignoreEveryOpenFolderBelowIt )
    {
        const std::set<std::string> open{ "", "src", "src/detail", "docs" };

        EXPECT_EQ( foldersToReread( "src/main.cpp", true, open ), ( std::vector<std::string>{ "src" } ) );
        EXPECT_TRUE( foldersToReread( "src/main.cpp", false, open ).empty() ) << "a write changes no name";
        EXPECT_TRUE( foldersToReread( "build/out.o", true, open ).empty() ) << "a folder not open is not read";
        EXPECT_EQ( foldersToReread( ".gitignore", false, open ), ( std::vector<std::string>{ "", "docs", "src", "src/detail" } ) );
        EXPECT_EQ( foldersToReread( "src/.gitignore", true, open ), ( std::vector<std::string>{ "src", "src/detail" } ) );
        EXPECT_EQ( foldersToReread( "src/.GitIgnore", false, open ), ( std::vector<std::string>{ "src", "src/detail" } ) );
    }
}
