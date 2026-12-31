/**
 * @file CallSituation.cpp
 * @brief Which calls run without asking the person: one test for each rule that lets one, beside the nearest call the
 *        person is asked about (AssistantInterface.md 5.6's table).
 */

#include <gtest/gtest.h>
#include <optional>
#include <string>
#include <string_view>

import Mila;
import Assistant.AppChanges;
import Assistant.CallSituation;
import Assistant.CommandTool;
import Assistant.DataTools;
import Assistant.ProgramTool;
import Assistant.TaskPlan;
import Assistant.UnaskedRule;
import Assistant.WorkspaceTools;

namespace Mila::Assistant
{
    void PrintTo( const std::optional<UnaskedRule>& rule, std::ostream* out )
    {
        *out << ( rule ? "unasked by rule " + std::to_string( static_cast<int>( *rule ) ) : std::string( "asked" ) );
    }
}

namespace Mila::Tests::Apps::Assistant
{
    using namespace Mila::Assistant;
    using Mila::Agents::FolderAccess;
    using Mila::Agents::ToolNeeds;
    using Mila::Agents::ToolPermission;

    namespace
    {
        constexpr std::optional<UnaskedRule> kAsked = std::nullopt;

        constexpr ToolNeeds kReads{ .reads_files = true };
        constexpr ToolNeeds kWrites{ .reads_files = true, .writes_files = true };
        constexpr ToolNeeds kNetwork{ .uses_network = true };

        CallSituation call( std::string_view name, ToolNeeds needs = {}, std::string_view arguments = "{}" )
        {
            return { .name = name, .arguments = arguments, .needs = needs };
        }

        /// The call made in a project that works in its own folder.
        CallSituation inProject( CallSituation made, FolderAccess access = FolderAccess::ReadWrite )
        {
            made.in_project = true;
            made.has_folder = true;
            made.folder_is_projects = true;
            made.folder_access = access;

            return made;
        }

        CallSituation exposed( CallSituation made )
        {
            made.exposed = true;

            return made;
        }
    }

    // The call that once ran unasked was of a tool with no rule here: such a call is asked wherever it is made.
    TEST( CallSituationTest, ACallNoRuleNamesIsAsked )
    {
        EXPECT_EQ( unaskedRule( call( "get_weather" ) ), kAsked );
        EXPECT_EQ( unaskedRule( exposed( call( "get_weather" ) ) ), kAsked );
        EXPECT_EQ( unaskedRule( inProject( call( "get_weather" ) ) ), kAsked );
        EXPECT_EQ( unaskedRule( inProject( call( "get_weather", kNetwork ) ) ), kAsked );
    }

    TEST( CallSituationTest, APageAndASearchAreAskedInEveryChat )
    {
        for ( const std::string_view name : { "read_web_page", "web_search" } )
        {
            EXPECT_EQ( unaskedRule( call( name, kNetwork ) ), kAsked ) << name;
            EXPECT_EQ( unaskedRule( inProject( exposed( call( name, kNetwork ) ) ) ), kAsked ) << name;
        }
    }

    TEST( CallSituationTest, ACallThatCannotRunWhereThePersonIsIsNotAsked )
    {
        CallSituation made = call( "write_file", kWrites );
        made.cannot_run_here = true;

        EXPECT_EQ( unaskedRule( made ), UnaskedRule::CannotRunHere );
    }

    TEST( CallSituationTest, AFolderIsAskedForUnlessTheChatOrItsProjectHasOne )
    {
        CallSituation made = call( WorkspaceTools::kRequestFolderName );
        made.in_project = true;

        EXPECT_EQ( unaskedRule( made ), kAsked );

        made.project_has_folder = true;
        EXPECT_EQ( unaskedRule( made ), UnaskedRule::ProjectFolder );

        made.has_folder = true;
        EXPECT_EQ( unaskedRule( made ), UnaskedRule::FolderHeld );
    }

    TEST( CallSituationTest, TheWorkspaceIsSearchedUnaskedInAChatNotExposedOrInThePlaceInFocusAlone )
    {
        for ( const std::string_view name : { WorkspaceTools::kSearchWorkspaceName, WorkspaceTools::kReadFoundName } )
        {
            CallSituation made = call( name );
            EXPECT_EQ( unaskedRule( made ), UnaskedRule::SearchOfWorkspace ) << name;

            made.exposed = true;
            EXPECT_EQ( unaskedRule( made ), kAsked ) << name;
            EXPECT_EQ( unaskedRule( inProject( made ) ), kAsked ) << name;

            made.beyond_focus = false;
            EXPECT_EQ( unaskedRule( made ), UnaskedRule::SearchOfWorkspace ) << name;
        }
    }

    TEST( CallSituationTest, TheDateAndWhereThePersonIsAreNeverAsked )
    {
        EXPECT_EQ( unaskedRule( call( WorkspaceTools::kWhereAndWhenName ) ), UnaskedRule::WhereAndWhen );
        EXPECT_EQ( unaskedRule( exposed( call( WorkspaceTools::kWhereAndWhenName ) ) ), UnaskedRule::WhereAndWhen );
    }

    TEST( CallSituationTest, AProgramIsAskedAndHowItEndedIsNot )
    {
        EXPECT_EQ( unaskedRule( inProject( call( ProgramTool::kName, ToolNeeds{ .reads_files = true, .runs_programs = true } ) ) ), kAsked );
        EXPECT_EQ( unaskedRule( inProject( exposed( call( ProgramTool::kResultName ) ) ) ), UnaskedRule::ProgramResult );
    }

    TEST( CallSituationTest, AFileInTheProjectsFolderIsReadAtEitherAccessAndWrittenOnlyAtReadAndChange )
    {
        for ( const bool from_outside : { false, true } )
        {
            const auto made = [from_outside]( CallSituation situation ) { return from_outside ? exposed( situation ) : situation; };

            EXPECT_EQ( unaskedRule( made( inProject( call( "read_file", kReads ), FolderAccess::Read ) ) ), UnaskedRule::ProjectFile );
            EXPECT_EQ( unaskedRule( made( inProject( call( "write_file", kWrites ) ) ) ), UnaskedRule::ProjectFile );
            EXPECT_EQ( unaskedRule( made( inProject( call( AppChanges::kChangeName, kWrites ) ) ) ), UnaskedRule::ProjectFile );
            EXPECT_EQ( unaskedRule( made( inProject( call( "write_file", kWrites ), FolderAccess::Read ) ) ), kAsked );
        }
    }

    TEST( CallSituationTest, AFileInAFolderThePersonChoseForTheChatIsAsked )
    {
        CallSituation made = inProject( call( "write_file", kWrites ) );
        made.folder_is_projects = false;

        EXPECT_EQ( unaskedRule( made ), kAsked );

        made.needs = kReads;
        EXPECT_EQ( unaskedRule( made ), kAsked );
    }

    // The search of every project's records is an app's, which asks by another path, and is no rule's here.
    TEST( CallSituationTest, AProjectsRecordsAreReadUnasked )
    {
        EXPECT_EQ( unaskedRule( inProject( exposed( call( DataTools::kReadName ) ) ) ), UnaskedRule::ProjectRecords );
        EXPECT_EQ( unaskedRule( inProject( exposed( call( DataTools::kListName ) ) ) ), UnaskedRule::ProjectRecords );
        EXPECT_EQ( unaskedRule( inProject( exposed( call( DataTools::kSearchName ) ) ) ), kAsked );
    }

    TEST( CallSituationTest, ACommandRunsUnaskedOnlyWithNoNetworkInTheProjectsFolderOnceAllowed )
    {
        constexpr std::string_view kOffline = R"({"command":"dir"})";
        constexpr std::string_view kOnline = R"({"command":"git pull","network":true})";

        CallSituation made = inProject( call( CommandTool::kName, CommandTool::needs(), kOffline ) );
        EXPECT_EQ( unaskedRule( made ), kAsked );

        made.commands_allowed = true;
        EXPECT_EQ( unaskedRule( made ), UnaskedRule::CommandAllowedForChat );

        made.arguments = kOnline;
        EXPECT_EQ( unaskedRule( made ), kAsked );

        made.arguments = kOffline;
        made.folder_access = FolderAccess::Read;
        EXPECT_EQ( unaskedRule( made ), kAsked );

        made.folder_access = FolderAccess::ReadWrite;
        made.folder_is_projects = false;
        EXPECT_EQ( unaskedRule( made ), kAsked );
    }

    TEST( CallSituationTest, TheWorkspaceIsChangedUnaskedOnlyInAChatNotExposedAndADeletionNever )
    {
        for ( const std::string_view name : { WorkspaceTools::kMakeProjectName, WorkspaceTools::kChangeProjectName, WorkspaceTools::kRenameChatName } )
        {
            EXPECT_EQ( unaskedRule( call( name ) ), UnaskedRule::WorkspaceChange ) << name;
            EXPECT_EQ( unaskedRule( exposed( call( name ) ) ), kAsked ) << name;
        }

        EXPECT_EQ( unaskedRule( call( WorkspaceTools::kDeleteName ) ), kAsked );
        EXPECT_EQ( unaskedRule( exposed( call( WorkspaceTools::kDeleteName ) ) ), kAsked );
    }

    TEST( CallSituationTest, TheProjectsNoteIsNeverAsked )
    {
        EXPECT_EQ( unaskedRule( exposed( call( WorkspaceTools::kNoteUnderstandingName ) ) ), UnaskedRule::ProjectNote );
        EXPECT_EQ( unaskedRule( exposed( call( WorkspaceTools::kReadProjectNotesName ) ) ), UnaskedRule::ProjectNote );
        EXPECT_EQ( unaskedRule( exposed( call( WorkspaceTools::kReadMarkedNotesName ) ) ), UnaskedRule::ProjectNote );
    }

    // They only wait for the person, so nothing is asked twice; with any other change the call is asked as one is.
    TEST( CallSituationTest, InstructionsAloneAreSuggestedUnasked )
    {
        const auto change = []( std::string_view arguments ) { return exposed( call( WorkspaceTools::kChangeProjectName, {}, arguments ) ); };

        EXPECT_EQ( unaskedRule( change( R"({"project":"Garden","instructions":"Use centimetres."})" ) ), UnaskedRule::SuggestedInstructions );
        EXPECT_EQ( unaskedRule( change( R"({"project":"Garden","instructions":"Use centimetres.","name":"Allotment"})" ) ), kAsked );
        EXPECT_EQ( unaskedRule( change( R"({"project":"Garden","purpose":"Growing."})" ) ), kAsked );
        EXPECT_EQ( unaskedRule( change( "not json" ) ), kAsked );
    }

    TEST( CallSituationTest, APlaceIsAskedOnlyWhenThePersonHasSeveralToChooseFrom )
    {
        CallSituation made = exposed( call( WorkspaceTools::kOpenPlaceName ) );
        EXPECT_EQ( unaskedRule( made ), UnaskedRule::OpenPlace );

        made.places = 1;
        EXPECT_EQ( unaskedRule( made ), UnaskedRule::OpenPlace );

        made.places = 2;
        EXPECT_EQ( unaskedRule( made ), kAsked );
    }

    TEST( CallSituationTest, AFileCallWithNoFolderIsNotAskedSinceItsGrantRefusesIt )
    {
        EXPECT_EQ( unaskedRule( call( "read_file", kReads ) ), UnaskedRule::NoFolder );
        EXPECT_EQ( unaskedRule( call( "read_web_page", kNetwork ) ), kAsked );
    }

    // What the gate allows before the session is asked at all: these names and no others.
    TEST( CallSituationTest, TheStandingRulesAllowThePlanAndWhatThePersonSaidOfThemselvesOnly )
    {
        const Mila::Agents::ToolRules rules = WorkspaceTools::standingRules();

        for ( const std::string_view name : { TaskPlan::kMakeName, TaskPlan::kUpdateName, TaskPlan::kChangeName, TaskPlan::kReadName,
            WorkspaceTools::kRememberNameName, WorkspaceTools::kSkipQuestionName, WorkspaceTools::kRememberAboutUserName } )
        {
            EXPECT_EQ( rules.decide( name, "{}" ), ToolPermission::Allow ) << name;
        }

        for ( const std::string_view name : { std::string_view( "get_weather" ), std::string_view( "write_file" ), std::string_view( "read_web_page" ), CommandTool::kName,
            ProgramTool::kName, WorkspaceTools::kRequestFolderName, WorkspaceTools::kMakeProjectName, WorkspaceTools::kDeleteName } )
        {
            EXPECT_EQ( rules.decide( name, "{}" ), ToolPermission::Ask ) << name;
        }
    }
}
