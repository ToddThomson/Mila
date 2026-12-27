/**
 * @file ProjectHistory.cpp
 * @brief A project's files recorded after each change and put back byte for byte, with nothing lost that the history
 *        holds no copy of, and the person's own repository untouched (AssistantProjects.md 3).
 */

#include <gtest/gtest.h>
#include <git2.h>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <format>
#include <fstream>
#include <iterator>
#include <map>
#include <optional>
#include <stdexcept>
#include <stop_token>
#include <string>
#include <vector>

#if defined( _WIN32 )
#include <share.h>
#endif

import Assistant.FileChange;
import Assistant.HistoryVersion;
import Assistant.ProjectHistory;
import Assistant.VersionOrigin;

namespace Mila::Tests::Apps::Assistant
{
    using namespace Mila::Assistant;
    using namespace std::string_literals;

    namespace
    {
        namespace fs = std::filesystem;

        const VersionOrigin kPerson{};
        const VersionOrigin kMila{ .by_mila = true, .chat = "chat-1", .call = "call-2", .model = "a-model", .step = "3" };

        /// Reaches paths over 260 characters, as the history does.
        fs::path reachable( const fs::path& path )
        {
#if defined( _WIN32 )
            return fs::path( L"\\\\?\\" + fs::absolute( path ).lexically_normal().make_preferred().wstring() );
#else
            return path;
#endif
        }

        void write( const fs::path& path, const std::string& bytes )
        {
            fs::create_directories( reachable( path ).parent_path() );
            std::ofstream( reachable( path ), std::ios::binary ) << bytes;
        }

        std::optional<std::string> read( const fs::path& path )
        {
            std::ifstream in( reachable( path ), std::ios::binary );

            if ( !in )
            {
                return std::nullopt;
            }

            return std::string( std::istreambuf_iterator<char>( in ), std::istreambuf_iterator<char>() );
        }

        /// Every file under a folder with its bytes, to tell whether anything there was touched.
        std::map<std::string, std::string> contents( const fs::path& folder )
        {
            std::map<std::string, std::string> files;

            for ( const auto& entry : fs::recursive_directory_iterator( folder ) )
            {
                if ( entry.is_regular_file() )
                {
                    files.emplace( entry.path().generic_string(), read( entry.path() ).value_or( "?" ) );
                }
            }

            return files;
        }

        /// A folder that leads to another: a junction on Windows, which needs no privilege.
        bool linkFolder( const fs::path& link, const fs::path& target )
        {
#if defined( _WIN32 )
            return std::system( std::format( "mklink /J \"{}\" \"{}\" >nul", fs::path( link ).make_preferred().string(),
                fs::path( target ).make_preferred().string() ).c_str() ) == 0;
#else
            fs::create_directory_symlink( target, link );

            return true;
#endif
        }

        class ProjectHistoryTest : public ::testing::Test
        {
        protected:

            void SetUp() override
            {
                base = fs::temp_directory_path() / std::format( "mila-history-{}-{}", ::testing::UnitTest::GetInstance()->current_test_info()->name(),
                    std::chrono::steady_clock::now().time_since_epoch().count() );
                root = base / "project";
                fs::create_directories( root );
            }

            void TearDown() override
            {
                std::error_code error;
                fs::remove_all( reachable( base ), error );
            }

            /// The kinds of change a version made, by path.
            static std::map<std::string, FileChange::Kind> kinds( const std::vector<FileChange>& changes )
            {
                std::map<std::string, FileChange::Kind> found;

                for ( const FileChange& change : changes )
                {
                    found.emplace( change.path, change.kind );
                }

                return found;
            }

            fs::path base;
            fs::path root;
        };
    }

    TEST_F( ProjectHistoryTest, AStoppedRecordMakesNoVersionAndTheNextGoesOn )
    {
        write( root / "a.txt", "one" );
        ProjectHistory history( root );
        std::stop_source stop;
        stop.request_stop();

        const ProjectHistory::Recorded stopped = history.record( kPerson, stop.get_token() );
        EXPECT_TRUE( stopped.stopped );
        EXPECT_TRUE( stopped.version.empty() );
        EXPECT_TRUE( history.versions( 10 ).empty() );

        const ProjectHistory::Recorded whole = history.record( kPerson );
        EXPECT_FALSE( whole.stopped );
        EXPECT_EQ( history.changes( whole.version ).size(), 1u );
    }

    TEST_F( ProjectHistoryTest, AVersionThatWouldTakeTooMuchOfTheDriveIsRefusedBesideASmallChangeKept )
    {
        write( root / "a.txt", "one" );
        const std::uint64_t whole_drive = fs::space( root ).available;

        // One part in so many leaves room for less than the file.
        ProjectHistory no_room( root, ProjectHistory::kMostFileBytes, whole_drive );
        EXPECT_THROW( (void)no_room.record( kPerson ), std::runtime_error );
        EXPECT_EQ( read( root / "a.txt" ), "one" );

        ProjectHistory history( root );
        EXPECT_FALSE( history.record( kPerson ).version.empty() );
    }

    TEST_F( ProjectHistoryTest, AVersionIsMadeOnlyWhenAFileChanged )
    {
        ProjectHistory history( root );
        EXPECT_FALSE( history.record( kPerson ).version.empty() ) << "the first is a version of an empty project too";
        EXPECT_TRUE( history.record( kPerson ).version.empty() );

        write( root / "a.txt", "one" );
        const std::string made = history.record( kMila ).version;
        EXPECT_FALSE( made.empty() );
        EXPECT_TRUE( history.record( kMila ).version.empty() );
        EXPECT_EQ( kinds( history.changes( made ) ), ( std::map<std::string, FileChange::Kind>{ { "a.txt", FileChange::Kind::Added } } ) );
        EXPECT_EQ( history.versions( 10 ).size(), 2u );
    }

    TEST_F( ProjectHistoryTest, AVersionSaysWhoMadeItAndDuringWhat )
    {
        ProjectHistory history( root );
        write( root / "a.txt", "one" );
        const std::string first = history.record( kPerson ).version;
        write( root / "a.txt", "two" );
        write( root / "b.txt", "b" );
        const std::string second = history.record( kMila ).version;
        write( root / "b.txt", "c" );
        history.record( kPerson );

        const std::vector<HistoryVersion> versions = history.versions( 10 );
        ASSERT_EQ( versions.size(), 3u );
        EXPECT_EQ( versions[ 1 ].id, second );
        EXPECT_EQ( versions[ 1 ].parent, first );
        EXPECT_TRUE( versions[ 1 ].origin.by_mila );
        EXPECT_EQ( versions[ 1 ].origin.chat, "chat-1" );
        EXPECT_EQ( versions[ 1 ].origin.call, "call-2" );
        EXPECT_EQ( versions[ 1 ].origin.model, "a-model" );
        EXPECT_EQ( versions[ 1 ].origin.step, "3" );
        EXPECT_FALSE( versions[ 2 ].origin.by_mila );
        EXPECT_TRUE( versions[ 2 ].parent.empty() );
        EXPECT_LT( std::chrono::abs( std::chrono::system_clock::now() - versions[ 0 ].time ), std::chrono::minutes( 1 ) );

        const std::vector<HistoryVersion> of_a = history.versions( 10, "a.txt" );
        ASSERT_EQ( of_a.size(), 2u ) << "the third version did not change it";
        EXPECT_EQ( of_a[ 0 ].id, second );
        EXPECT_EQ( history.versions( 1 ).size(), 1u );
    }

    // The person's git rules would change the bytes git itself keeps: line endings by eol=lf, a large file by LFS.
    TEST_F( ProjectHistoryTest, EveryByteComesBackWhateverThePersonsGitRulesSay )
    {
        const std::map<std::string, std::string> files{ { ".gitattributes", "* text=auto eol=lf\n*.big filter=lfs diff=lfs merge=lfs -text\n" },
            { "crlf.txt", "one\r\ntwo\r\n" }, { "mixed.txt", "a\r\nb\nc\r" }, { "bytes.dat", "\0\1\2\xff\r\n\0"s }, { "x.big", "large" }, { "none.txt", "" } };

        for ( const auto& [ name, bytes ] : files )
        {
            write( root / name, bytes );
        }

        ProjectHistory history( root );
        const std::string version = history.record( kPerson ).version;

        for ( const auto& [ name, bytes ] : files )
        {
            fs::remove( root / name );
        }

        const auto restored = history.restore( version, {}, kMila );
        EXPECT_TRUE( restored.not_restored.empty() );
        EXPECT_EQ( restored.files.size(), files.size() );

        for ( const auto& [ name, bytes ] : files )
        {
            EXPECT_EQ( read( root / name ), bytes ) << name;
        }
    }

    TEST_F( ProjectHistoryTest, ARestoreIsAVersionThatIsItselfUndone )
    {
        ProjectHistory history( root );
        write( root / "a.txt", "one" );
        const std::string first = history.record( kPerson ).version;
        write( root / "a.txt", "two" );
        const std::string second = history.record( kMila ).version;

        const auto undone = history.restore( first, {}, kMila );
        EXPECT_EQ( read( root / "a.txt" ), "one" );
        EXPECT_TRUE( undone.saved_first.empty() );
        ASSERT_FALSE( undone.version.empty() );
        EXPECT_EQ( history.versions( 1 ).front().restored_from, first );

        history.restore( second, {}, kMila );
        EXPECT_EQ( read( root / "a.txt" ), "two" );
        EXPECT_EQ( history.versions( 10 ).size(), 4u );
        EXPECT_TRUE( history.restore( second, {}, kMila ).version.empty() ) << "nothing differed";
    }

    TEST_F( ProjectHistoryTest, ThePersonsUnrecordedWorkIsKeptBeforeARestore )
    {
        ProjectHistory history( root );
        write( root / "a.txt", "one" );
        const std::string first = history.record( kMila ).version;
        write( root / "a.txt", "the person's own work" );

        const auto restored = history.restore( first, {}, kMila );
        EXPECT_EQ( read( root / "a.txt" ), "one" );
        ASSERT_FALSE( restored.saved_first.empty() );
        EXPECT_FALSE( history.versions( 2 ).back().origin.by_mila );

        history.restore( restored.saved_first, {}, kMila );
        EXPECT_EQ( read( root / "a.txt" ), "the person's own work" );
    }

    TEST_F( ProjectHistoryTest, OnlyThePathsAskedAreRestored )
    {
        ProjectHistory history( root );

        for ( const char* name : { "a.txt", "src/b.txt", "src/deep/c.txt", "src2/d.txt" } )
        {
            write( root / name, "one" );
        }

        const std::string first = history.record( kPerson ).version;

        for ( const char* name : { "a.txt", "src/b.txt", "src/deep/c.txt", "src2/d.txt" } )
        {
            write( root / name, "two" );
        }

        const std::vector<std::string> asked{ "src/" };
        EXPECT_EQ( history.restore( first, asked, kMila ).files.size(), 2u );
        EXPECT_EQ( read( root / "a.txt" ), "two" );
        EXPECT_EQ( read( root / "src/b.txt" ), "one" );
        EXPECT_EQ( read( root / "src/deep/c.txt" ), "one" );
        EXPECT_EQ( read( root / "src2/d.txt" ), "two" );
    }

    TEST_F( ProjectHistoryTest, AFileMadeSinceGoesWithTheFoldersItLeavesEmpty )
    {
        ProjectHistory history( root );
        write( root / "a.txt", "one" );
        fs::create_directories( root / "kept" );
        const std::string first = history.record( kPerson ).version;
        write( root / "new/deep/b.txt", "b" );

        history.restore( first, {}, kMila );
        EXPECT_FALSE( fs::exists( root / "new" ) );
        EXPECT_TRUE( fs::exists( root / "kept" ) ) << "a folder the restore did not empty stays";
        EXPECT_TRUE( fs::exists( root ) );
    }

    TEST_F( ProjectHistoryTest, AFileThatBecameAFolderComesBackAndGoesBack )
    {
        ProjectHistory history( root );
        write( root / "thing", "a file" );
        const std::string file = history.record( kPerson ).version;
        fs::remove( root / "thing" );
        write( root / "thing/inside.txt", "in a folder" );
        const std::string folder = history.record( kMila ).version;

        EXPECT_TRUE( history.restore( file, {}, kMila ).not_restored.empty() );
        EXPECT_EQ( read( root / "thing" ), "a file" );
        EXPECT_TRUE( history.restore( folder, {}, kMila ).not_restored.empty() );
        EXPECT_EQ( read( root / "thing/inside.txt" ), "in a folder" );
    }

    TEST_F( ProjectHistoryTest, WhatTheIgnoreRulesLeaveOutIsNeitherRecordedNorTouched )
    {
        ProjectHistory history( root );
        write( root / ".gitignore", "secret.env\n" );
        write( root / "a.txt", "one" );
        const std::string first = history.record( kPerson ).version;
        write( root / "secret.env", "key" );
        write( root / "build/a.obj", "object" );
        EXPECT_TRUE( history.record( kMila ).version.empty() );

        write( root / "a.txt", "two" );
        history.restore( first, {}, kMila );
        EXPECT_EQ( read( root / "a.txt" ), "one" );
        EXPECT_EQ( read( root / "secret.env" ), "key" );
        EXPECT_EQ( read( root / "build/a.obj" ), "object" );
    }

    // Otherwise a rule added later would show the file as removed, and a restore would write over what it became.
    TEST_F( ProjectHistoryTest, AFileOnceRecordedStaysSoWhenARuleLaterNamesIt )
    {
        ProjectHistory history( root );
        write( root / "notes/a.txt", "one" );
        const std::string first = history.record( kPerson ).version;
        write( root / ".gitignore", "notes/\n" );
        write( root / "notes/a.txt", "two" );
        write( root / "notes/b.txt", "never recorded" );

        const std::string second = history.record( kMila ).version;
        EXPECT_EQ( kinds( history.changes( second ) ), ( std::map<std::string, FileChange::Kind>{
            { ".gitignore", FileChange::Kind::Added }, { "notes/a.txt", FileChange::Kind::Changed } } ) );

        history.restore( first, {}, kMila );
        EXPECT_EQ( read( root / "notes/a.txt" ), "one" );
        history.restore( second, {}, kMila );
        EXPECT_EQ( read( root / "notes/a.txt" ), "two" );
        EXPECT_EQ( read( root / "notes/b.txt" ), "never recorded" ) << "the second version's rules left it out";
        EXPECT_TRUE( history.restore( second, {}, kMila ).version.empty() );
    }

    TEST_F( ProjectHistoryTest, AFileTheHistoryHasNoCopyOfIsNeverWrittenOver )
    {
        ProjectHistory history( root );
        write( root / "settings.env", "old" );
        const std::string first = history.record( kPerson ).version;
        fs::remove( root / "settings.env" );
        write( root / ".gitignore", "settings.env\n" );
        history.record( kPerson );
        write( root / "settings.env", "the only copy" );

        const auto restored = history.restore( first, {}, kMila );
        EXPECT_TRUE( restored.not_restored.contains( "settings.env" ) );
        EXPECT_EQ( read( root / "settings.env" ), "the only copy" );
    }

    TEST_F( ProjectHistoryTest, AFileOverTheLimitIsNamedAndLeftAsItIs )
    {
        ProjectHistory history( root, 8 );
        write( root / "small.txt", "small" );
        write( root / "grows.txt", "one" );
        write( root / "large.txt", "more than eight" );
        const auto first = history.record( kPerson );
        EXPECT_EQ( first.left_out.size(), 1u );
        EXPECT_TRUE( first.left_out.contains( "large.txt" ) );

        write( root / "small.txt", "two" );
        write( root / "grows.txt", "two" );
        history.record( kMila );
        write( root / "grows.txt", "now more than eight" );

        const auto restored = history.restore( first.version, {}, kMila );
        EXPECT_EQ( read( root / "small.txt" ), "small" );
        EXPECT_TRUE( restored.not_restored.contains( "grows.txt" ) );
        EXPECT_EQ( read( root / "grows.txt" ), "now more than eight" );
        EXPECT_EQ( read( root / "large.txt" ), "more than eight" );
    }

    TEST_F( ProjectHistoryTest, ThePersonsOwnRepositoryIsNotTouched )
    {
        ProjectHistory history( root );
        write( root / "a.txt", "one" );
        history.record( kPerson );
        EXPECT_FALSE( fs::exists( root / ".git" ) ) << "no git file is written into the person's folder";
        EXPECT_EQ( read( root / ".mila/.gitignore" ), "*\n" );

        git_repository* theirs = nullptr;
        ASSERT_EQ( git_repository_init( &theirs, root.string().c_str(), 0 ), 0 );
        git_repository_free( theirs );
        ASSERT_EQ( git_repository_init( &theirs, ( root / "nested" ).string().c_str(), 0 ), 0 );
        git_repository_free( theirs );
        write( root / "nested/inside.txt", "inside" );
        const auto outer = contents( root / ".git" );
        const auto nested = contents( root / "nested/.git" );

        const std::string version = history.record( kPerson ).version;
        EXPECT_EQ( kinds( history.changes( version ) ), ( std::map<std::string, FileChange::Kind>{ { "nested/inside.txt", FileChange::Kind::Added } } ) );
        write( root / "nested/inside.txt", "changed" );
        history.restore( version, {}, kMila );
        EXPECT_EQ( read( root / "nested/inside.txt" ), "inside" );
        EXPECT_EQ( contents( root / ".git" ), outer );
        EXPECT_EQ( contents( root / "nested/.git" ), nested );
    }

    // A second edit of the same size can fall within a file system's time step, and shows nothing but its contents.
    TEST_F( ProjectHistoryTest, AnEditThatChangesNeitherSizeNorTimeIsFound )
    {
        ProjectHistory history( root );
        write( root / "a.txt", "one" );
        const auto time = fs::last_write_time( root / "a.txt" );
        history.record( kPerson );
        write( root / "a.txt", "two" );
        fs::last_write_time( root / "a.txt", time );
        EXPECT_FALSE( history.record( kMila ).version.empty() );
    }

    TEST_F( ProjectHistoryTest, NamesInOtherScriptsAndLongPathsComeBack )
    {
        const fs::path named = root / fs::path( u8"n\u00e4me \u6587\u4ef6.txt" );
        fs::path deep = root;

        for ( int level = 0; level < 12; ++level )
        {
            deep /= "a_long_folder_name_of_thirty_ch";
        }

        ProjectHistory history( root );
        write( named, "named" );
        write( deep / "deep.txt", "deep" );
        const auto first = history.record( kPerson );
        EXPECT_TRUE( first.left_out.empty() );
        fs::remove( named );
        fs::remove_all( reachable( root / "a_long_folder_name_of_thirty_ch" ) );

        const auto restored = history.restore( first.version, {}, kMila );
        EXPECT_EQ( read( named ), "named" );
        EXPECT_EQ( read( deep / "deep.txt" ), "deep" );

        for ( const auto& [ path, why ] : restored.not_restored )
        {
            ADD_FAILURE() << path << ": " << why;
        }
    }

    TEST_F( ProjectHistoryTest, NothingIsRecordedOrWrittenThroughALinkOutOfTheProject )
    {
        const fs::path outside = base / "outside";
        write( outside / "a.txt", "outside" );
        ProjectHistory history( root );
        write( root / "src/a.txt", "one" );
        const std::string first = history.record( kPerson ).version;
        fs::remove_all( root / "src" );
        ASSERT_TRUE( linkFolder( root / "src", outside ) );

        for ( const FileChange& change : history.changes( history.record( kMila ).version ) )
        {
            EXPECT_TRUE( change.path == "src/a.txt" ? change.kind == FileChange::Kind::Removed : change.path == "src" ) << change.path;
        }

        const std::vector<std::string> asked{ "src/a.txt" };
        EXPECT_TRUE( history.restore( first, asked, kMila ).not_restored.contains( "src/a.txt" ) );
        EXPECT_EQ( contents( outside ), ( std::map<std::string, std::string>{ { ( outside / "a.txt" ).generic_string(), "outside" } } ) );
    }

    TEST_F( ProjectHistoryTest, NoHistoryIsKeptWhereMilasFolderIsALink )
    {
        fs::create_directories( base / "outside" );
        ASSERT_TRUE( linkFolder( root / ".mila", base / "outside" ) );
        ProjectHistory history( root );
        EXPECT_THROW( history.record( kPerson ), std::runtime_error );
        EXPECT_TRUE( fs::is_empty( base / "outside" ) );
    }

    // A project's folder may come from anywhere, with a history someone else wrote.
    TEST_F( ProjectHistoryTest, APathThatLeadsOutOfTheProjectIsNotWritten )
    {
        ProjectHistory history( root );
        write( root / "a.txt", "one" );
        history.record( kPerson );

        git_repository* repository = nullptr;
        ASSERT_EQ( git_repository_open_bare( &repository, ( root / ".mila/History" ).string().c_str() ), 0 );
        git_odb* objects = nullptr;
        ASSERT_EQ( git_repository_odb( &objects, repository ), 0 );
        git_oid blob, inner, outer, id;
        ASSERT_EQ( git_blob_create_from_buffer( &blob, repository, "evil", 4 ), 0 );
        const std::string file = "100644 evil.txt"s + '\0' + std::string( reinterpret_cast<const char*>( blob.id ), 20 );
        ASSERT_EQ( git_odb_write( &inner, objects, file.data(), file.size(), GIT_OBJECT_TREE ), 0 );
        const std::string folder = "40000 .."s + '\0' + std::string( reinterpret_cast<const char*>( inner.id ), 20 );
        ASSERT_EQ( git_odb_write( &outer, objects, folder.data(), folder.size(), GIT_OBJECT_TREE ), 0 );
        char tree[ 41 ]{};
        git_oid_tostr( tree, sizeof( tree ), &outer );
        const std::string commit = std::format( "tree {}\nauthor a <a@b> 1 +0000\ncommitter a <a@b> 1 +0000\n\nx\n", tree );
        ASSERT_EQ( git_odb_write( &id, objects, commit.data(), commit.size(), GIT_OBJECT_COMMIT ), 0 );
        char version[ 41 ]{};
        git_oid_tostr( version, sizeof( version ), &id );
        git_odb_free( objects );
        git_repository_free( repository );

        const std::vector<std::string> asked{ "../evil.txt" };
        EXPECT_TRUE( history.restore( version, asked, kMila ).not_restored.contains( "../evil.txt" ) );
        EXPECT_FALSE( fs::exists( base / "evil.txt" ) );
    }

    TEST_F( ProjectHistoryTest, ALockACrashLeftIsClearedAndOneInUseIsNot )
    {
        ProjectHistory history( root );
        write( root / "a.txt", "one" );
        history.record( kPerson );
        const fs::path lock = root / ".mila/History/index.lock";
        write( lock, "" );
        write( root / "a.txt", "two" );
        EXPECT_THROW( history.record( kMila ), std::runtime_error );
        EXPECT_EQ( read( root / "a.txt" ), "two" );

        fs::last_write_time( lock, fs::file_time_type::clock::now() - std::chrono::minutes( 5 ) );
        EXPECT_FALSE( history.record( kMila ).version.empty() );
    }

    TEST_F( ProjectHistoryTest, ALostIndexIsMadeAgainFromTheLastVersion )
    {
        ProjectHistory history( root );
        write( root / "a.txt", "one" );
        history.record( kPerson );
        fs::remove( root / ".mila/History/index" );
        EXPECT_TRUE( history.record( kPerson ).version.empty() );
        write( root / ".mila/History/index", "not an index" );
        write( root / "a.txt", "two" );
        EXPECT_FALSE( history.record( kMila ).version.empty() );
    }

    TEST_F( ProjectHistoryTest, AVersionThatIsNotThereIsRefused )
    {
        ProjectHistory history( root );
        EXPECT_TRUE( history.versions( 10 ).empty() );
        EXPECT_THROW( history.restore( std::string( 40, 'a' ), {}, kMila ), std::runtime_error );
        EXPECT_FALSE( fs::exists( root / ".mila" ) ) << "reading a project's history makes none";
        const std::string version = history.record( kPerson ).version;

        for ( const std::string& id : { ""s, "HEAD"s, version.substr( 0, 8 ), std::string( 40, 'a' ) } )
        {
            EXPECT_THROW( history.restore( id, {}, kMila ), std::runtime_error ) << id;
        }
    }

#if defined( _WIN32 )
    // A document open in Word: neither recorded nor replaced, and said, with every other file done.
    TEST_F( ProjectHistoryTest, AFileAnotherProgramHoldsIsNamedAndTheRestDone )
    {
        ProjectHistory history( root );
        write( root / "held.docx", "one" );
        write( root / "other.txt", "one" );
        const std::string first = history.record( kPerson ).version;
        write( root / "held.docx", "two" );
        write( root / "other.txt", "two" );
        std::FILE* held = _wfsopen( ( root / "held.docx" ).c_str(), L"rb", _SH_DENYRW );
        ASSERT_NE( held, nullptr );
        const auto restored = history.restore( first, {}, kMila );
        std::fclose( held );

        EXPECT_EQ( read( root / "other.txt" ), "one" );
        EXPECT_EQ( read( root / "held.docx" ), "two" );
        EXPECT_FALSE( history.record( kPerson ).version.empty() ) << "recorded once it is let go";
    }
#endif

#if defined( _WIN32 ) || defined( __APPLE__ )
    TEST_F( ProjectHistoryTest, ANameChangedOnlyInCaseIsOneFile )
    {
        ProjectHistory history( root );
        write( root / "Read.txt", "one" );
        const std::string first = history.record( kPerson ).version;
        fs::rename( root / "Read.txt", root / "README.txt" );
        fs::rename( root / "README.txt", root / "READ.txt" );
        EXPECT_EQ( kinds( history.changes( history.record( kMila ).version ) ), ( std::map<std::string, FileChange::Kind>{
            { "READ.txt", FileChange::Kind::Added }, { "Read.txt", FileChange::Kind::Removed } } ) );
        EXPECT_TRUE( history.restore( first, {}, kMila ).not_restored.empty() );
        EXPECT_EQ( fs::canonical( root / "read.txt" ).filename(), "Read.txt" );
        EXPECT_EQ( read( root / "Read.txt" ), "one" );
    }
#endif

#if !defined( _WIN32 )
    TEST_F( ProjectHistoryTest, AProgramStaysRunnableAndALinkStaysALink )
    {
        const auto runnable = [ this ] { return ( fs::status( root / "run.sh" ).permissions() & fs::perms::owner_exec ) != fs::perms::none; };
        ProjectHistory history( root );
        write( root / "run.sh", "#!/bin/sh\n" );
        fs::permissions( root / "run.sh", fs::perms::owner_all );
        fs::create_symlink( "run.sh", root / "link" );
        const std::string first = history.record( kPerson ).version;
        fs::permissions( root / "run.sh", fs::perms::owner_read | fs::perms::owner_write );
        fs::remove( root / "link" );
        write( root / "link", "a file now" );
        const std::string second = history.record( kMila ).version;
        EXPECT_EQ( history.changes( second ).size(), 2u );

        EXPECT_TRUE( history.restore( first, {}, kMila ).not_restored.empty() );
        EXPECT_TRUE( runnable() );
        EXPECT_EQ( fs::read_symlink( root / "link" ), "run.sh" );

        EXPECT_TRUE( history.restore( second, {}, kMila ).not_restored.empty() );
        EXPECT_FALSE( runnable() );
        EXPECT_FALSE( fs::is_symlink( root / "link" ) );
        EXPECT_EQ( read( root / "link" ), "a file now" );
        EXPECT_EQ( read( root / "run.sh" ), "#!/bin/sh\n" ) << "the link's own target was not written through";
    }
#endif
}
