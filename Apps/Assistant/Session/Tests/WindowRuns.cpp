/**
 * @file WindowRuns.cpp
 * @brief Programs with a window running beside Mila: each said as it opens and closes, the person's End reaching only
 *        its own run, a stopped reply ending it, and every run ended as Mila closes (Apps/AssistantWindowPrograms.md 5, 6).
 */

#include <gtest/gtest.h>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <format>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <stop_token>
#include <string>
#include <thread>
#include <utility>
#include <vector>

import nlohmann.json;
import Mila;
import Assistant.WindowRuns;

namespace Mila::Tests::Apps::Assistant
{
    using namespace Mila::Assistant;

    namespace
    {
        /// What the runs said, kept from whichever thread said it.
        class Said
        {
        public:

            WindowRuns::Send send()
            {
                return [this]( std::string_view type, nlohmann::ordered_json fields )
                    {
                        keep( type, std::move( fields ) );
                    };
            }

            /// The first message of @p type naming @p name, waited for up to a few seconds; null if none came.
            nlohmann::json waitFor( std::string_view type, std::string_view name )
            {
                std::unique_lock lock( mutex_ );
                nlohmann::json found = nullptr;
                const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds( 5 );

                changed_.wait_until( lock, deadline, [&]
                    {
                        found = findLocked( type, name );

                        return !found.is_null();
                    } );

                return found;
            }

            std::size_t count( std::string_view type )
            {
                std::lock_guard lock( mutex_ );
                std::size_t counted = 0;

                for ( const auto& [said_type, fields] : said_ )
                {
                    if ( said_type == type )
                    {
                        ++counted;
                    }
                }

                return counted;
            }

        private:

            void keep( std::string_view type, nlohmann::ordered_json fields )
            {
                {
                    std::lock_guard lock( mutex_ );
                    said_.emplace_back( std::string( type ), nlohmann::json::parse( fields.dump() ) );
                }

                changed_.notify_all();
            }

            nlohmann::json findLocked( std::string_view type, std::string_view name ) const
            {
                for ( const auto& [said_type, fields] : said_ )
                {
                    if ( said_type == type && fields.value( "name", std::string() ) == name )
                    {
                        return fields;
                    }
                }

                return nullptr;
            }

            std::mutex mutex_;
            std::condition_variable changed_;
            std::vector<std::pair<std::string, nlohmann::json>> said_;
        };

        WindowRuns::Named named( std::string name )
        {
            WindowRuns::Named run;
            run.project = "p";
            run.path = "build/" + name;
            run.name = std::move( name );

            return run;
        }

        /// A run that ends as it is told to, as the host ends a program on "end".
        Mila::Agents::ProgramResult untilStopped( std::stop_token stop )
        {
            std::mutex mutex;
            std::condition_variable_any stopped;
            std::unique_lock lock( mutex );
            stopped.wait_for( lock, stop, std::chrono::seconds( 30 ), [] { return false; } );

            Mila::Agents::ProgramResult result;
            result.stopped = stop.stop_requested();

            return result;
        }

        Mila::Agents::ProgramResult closedWith( std::int32_t exit_code, std::string output )
        {
            Mila::Agents::ProgramResult result;
            result.exit_code = exit_code;
            result.output = std::move( output );

            return result;
        }
    }

    TEST( WindowRuns, ARunIsSaidAsItOpensAndAsItClosesWithItsExitCode )
    {
        Said said;
        WindowRuns runs( said.send() );

        const Mila::Agents::ProgramResult result = runs.run( named( "calc.exe" ), []( std::stop_token )
            {
                return closedWith( 3, "result: 42\n" );
            }, {} );

        EXPECT_EQ( result.output, "result: 42\n" );

        const nlohmann::json opened = said.waitFor( "program.window_opened", "calc.exe" );
        const nlohmann::json closed = said.waitFor( "program.window_closed", "calc.exe" );

        ASSERT_FALSE( opened.is_null() );
        ASSERT_FALSE( closed.is_null() );
        EXPECT_EQ( opened[ "run" ], closed[ "run" ] );
        EXPECT_EQ( opened[ "project" ], "p" );
        EXPECT_EQ( opened[ "path" ], "build/calc.exe" );
        EXPECT_EQ( closed[ "exit_code" ], 3 );
        EXPECT_EQ( closed[ "ended" ], false );
        EXPECT_TRUE( closed[ "problem" ].is_null() );
        EXPECT_EQ( runs.running(), 0u );
    }

    TEST( WindowRuns, TheEndReachesOnlyItsOwnRunBesideAnotherThatGoesOn )
    {
        Said said;
        WindowRuns runs( said.send() );

        runs.start( named( "first.exe" ), untilStopped );
        runs.start( named( "second.exe" ), untilStopped );

        const nlohmann::json first = said.waitFor( "program.window_opened", "first.exe" );
        ASSERT_FALSE( said.waitFor( "program.window_opened", "second.exe" ).is_null() );
        ASSERT_FALSE( first.is_null() );

        EXPECT_TRUE( runs.handle( { { "type", "program.end" }, { "run", first[ "run" ] } } ) );

        const nlohmann::json closed = said.waitFor( "program.window_closed", "first.exe" );

        ASSERT_FALSE( closed.is_null() );
        EXPECT_EQ( closed[ "ended" ], true );
        EXPECT_TRUE( closed[ "exit_code" ].is_null() ) << "an ended program's exit code means nothing";
        EXPECT_EQ( said.count( "program.window_closed" ), 1u ) << "the other run goes on";
        EXPECT_EQ( runs.running(), 1u );
        EXPECT_FALSE( runs.end( first[ "run" ].get<std::uint64_t>() ) ) << "already ended";
    }

    TEST( WindowRuns, AStoppedReplyEndsItsRunBesideOneLeftToClose )
    {
        Said said;
        WindowRuns runs( said.send() );
        std::stop_source reply;

        std::thread stopper( [&]
            {
                said.waitFor( "program.window_opened", "calc.exe" );
                reply.request_stop();
            } );

        const auto started = std::chrono::steady_clock::now();
        const Mila::Agents::ProgramResult stopped = runs.run( named( "calc.exe" ), untilStopped, reply.get_token() );
        stopper.join();

        EXPECT_TRUE( stopped.stopped );
        EXPECT_LT( std::chrono::steady_clock::now() - started, std::chrono::seconds( 10 ) );

        const Mila::Agents::ProgramResult closed = runs.run( named( "other.exe" ), []( std::stop_token stop )
            {
                Mila::Agents::ProgramResult result;
                result.stopped = stop.stop_requested();

                return result;
            }, {} );

        EXPECT_FALSE( closed.stopped );
    }

    TEST( WindowRuns, ARunThatFailsIsClosedWithItsProblemAndTheFailureIsPassedOn )
    {
        Said said;
        WindowRuns runs( said.send() );

        EXPECT_THROW( runs.run( named( "calc.exe" ), []( std::stop_token ) -> Mila::Agents::ProgramResult
            {
                throw std::runtime_error( "mila-program-host.exe is not beside MXC's library" );
            }, {} ), std::runtime_error );

        const nlohmann::json closed = said.waitFor( "program.window_closed", "calc.exe" );

        ASSERT_FALSE( closed.is_null() );
        EXPECT_EQ( closed[ "problem" ], "mila-program-host.exe is not beside MXC's library" );
        EXPECT_EQ( runs.running(), 0u );
    }

    // Todd, 2026-12-16: the program ends when Mila closes.
    TEST( WindowRuns, EveryRunStillGoingIsEndedAsMilaClosesAndNoneStartsAfter )
    {
        Said said;

        {
            WindowRuns runs( said.send() );
            runs.start( named( "first.exe" ), untilStopped );
            runs.start( named( "second.exe" ), untilStopped );
            ASSERT_FALSE( said.waitFor( "program.window_opened", "first.exe" ).is_null() );
            ASSERT_FALSE( said.waitFor( "program.window_opened", "second.exe" ).is_null() );
        }

        EXPECT_EQ( said.count( "program.window_closed" ), 2u );
        EXPECT_EQ( said.waitFor( "program.window_closed", "first.exe" )[ "ended" ], true );
        EXPECT_EQ( said.waitFor( "program.window_closed", "second.exe" )[ "ended" ], true );
    }

    // Todd, 2026-12-19: Mila replies on its own when the program closes, so its end is told to the chat that ran it.
    TEST( WindowRuns, AChatsRunTellsHowItEndedWithItsChatBesideOneEndedAsMilaClosesWhichTellsNothing )
    {
        Said said;
        std::mutex mutex;
        std::condition_variable changed;
        std::vector<std::string> told;

        const auto tell = [&]( const WindowRuns::Named& run, const Mila::Agents::ProgramResult* result, std::string_view problem )
            {
                std::lock_guard lock( mutex );
                told.push_back( std::format( "{} {} {}", run.chat, result != nullptr ? result->exit_code : -1, problem ) );
                changed.notify_all();
            };

        {
            WindowRuns runs( said.send() );
            WindowRuns::Named chat_run = named( "calc.exe" );
            chat_run.chat = "conversation-1";

            runs.start( chat_run, []( std::stop_token ) { return closedWith( 0, "result: 42\n" ); }, tell );

            std::unique_lock lock( mutex );
            ASSERT_TRUE( changed.wait_for( lock, std::chrono::seconds( 5 ), [&] { return !told.empty(); } ) );
            EXPECT_EQ( told.front(), "conversation-1 0 " );
            EXPECT_EQ( said.waitFor( "program.window_opened", "calc.exe" )[ "chat" ], "conversation-1" );
            lock.unlock();

            WindowRuns::Named held = named( "held.exe" );
            held.chat = "conversation-1";
            runs.start( held, untilStopped, tell );
            ASSERT_FALSE( said.waitFor( "program.window_opened", "held.exe" ).is_null() );
            EXPECT_TRUE( runs.going( "conversation-1", "build/held.exe" ) );
            EXPECT_FALSE( runs.going( "conversation-2", "build/held.exe" ) );
        }

        std::lock_guard lock( mutex );
        EXPECT_EQ( told.size(), 1u ) << "a run ended as Mila closes is not told";
    }

    TEST( WindowRuns, OnlyAnEndIsHandledAndAnEndForNoRunChangesNothing )
    {
        Said said;
        WindowRuns runs( said.send() );

        EXPECT_FALSE( runs.handle( { { "type", "project.run_program" }, { "run", 1 } } ) );
        EXPECT_TRUE( runs.handle( { { "type", "program.end" }, { "run", 99 } } ) );
        EXPECT_TRUE( runs.handle( { { "type", "program.end" }, { "run", "not a run" } } ) );
        EXPECT_FALSE( runs.end( 99 ) );
        EXPECT_EQ( said.count( "program.window_closed" ), 0u );
    }
}
