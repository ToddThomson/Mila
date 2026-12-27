/**
 * @file SharedModelChecks.h
 * @brief The check every backend runs on agents over one model (Specifications/Apps/Assistant/AssistantMasterSession.md 8.3):
 *        a master (First) that sends while a worker (WhenIdle) is in the middle of its reply takes the device at the
 *        worker's next pause point, and both replies are the ones they give when the two never overlap.
 *        SharedModel.Cuda.cpp and SharedModel.Metal.cpp say which devices a model may open on.
 *
 * Include after `import Mila;`. Reads installed models from the model store, read only.
 */

#pragma once

#include <gtest/gtest.h>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <functional>
#include <initializer_list>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <thread>

namespace Mila::Tests::AI::SharedModelChecks
{
    using namespace Mila::Dnn;
    using namespace Mila::Deployment;
    using namespace Mila::Distribution;
    using namespace Mila::Agents;

    inline constexpr dim_t kContextLength = 8192;
    inline constexpr dim_t kReplyTokens = 96;

    // The worker's reply this far in when the master sends.
    inline constexpr int kWorkerTokensBeforeTheMaster = 24;

    inline constexpr const char* kSystemPrompt = "You are a careful assistant. Answer in plain sentences.";
    inline constexpr const char* kWorkerMessage = "Describe, step by step, how a bicycle's gears change the effort of pedalling.";
    inline constexpr const char* kMasterMessage = "What is the capital of Portugal, and what river runs through it?";

    /// A request for a device that holds the model at the test's context, or nothing: the backend's to say.
    using RequestThatFits = std::function<std::optional<Deployment::Request>( const std::string& name )>;

    /// The first of these names installed and runnable here. A Llama installed before architecture_version existed
    /// cannot open, and is passed over as the agent tests pass it over.
    inline std::optional<std::string> firstRunnable( std::initializer_list<const char*> names, const RequestThatFits& fits )
    {
        for ( const char* name : names )
        {
            const auto installed = InstalledModel::find( name );

            if ( !installed )
                continue;

            if ( installed->architecture() == "llama" && installed->stored().record.architecture_version.empty() )
                continue;

            if ( fits( name ) )
                return std::string( name );
        }

        return std::nullopt;
    }

    /// Greedy, so the replies depend on the model's arithmetic alone and not on whose draws came first.
    inline Session sessionFor()
    {
        return Session{}
            .withSystemPrompt( kSystemPrompt )
            .withSampling( SamplingOverride{ .top_k = 1 } )
            .withLimits( { .reply_tokens = kReplyTokens } );
    }

    /// A reply whole: its reasoning, which a thinking model may spend every token on, and its text.
    inline std::string wholeReply( const Response& response )
    {
        return response.reasoning + "\n----\n" + response.text;
    }

    struct Replies
    {
        std::string worker;
        std::string master;

        /// Only when the master sent mid-reply: the worker's tokens when the master's reply ended and at its own
        /// end, and how long the master waited for its first token.
        int worker_tokens_when_master_ended{ 0 };
        int worker_tokens{ 0 };
        std::chrono::duration<double, std::milli> master_wait{ 0 };
    };

    /// The worker answers in full and then the master: the replies when the two never overlap.
    inline Replies oneAfterTheOther( const std::string& name, const Deployment::Request& request )
    {
        auto shared = std::make_shared<SharedModel>( Agent::Handle::open( name, request ) );
        Agent worker( shared, sessionFor(), TurnPriority::WhenIdle );
        Agent master( shared, sessionFor(), TurnPriority::First );

        Replies replies;
        replies.worker = wholeReply( worker.respond( kWorkerMessage ) );
        replies.master = wholeReply( master.respond( kMasterMessage ) );

        return replies;
    }

    /// The master sends while the worker is in the middle of its reply, on another thread.
    inline Replies overlapping( const std::string& name, const Deployment::Request& request )
    {
        auto shared = std::make_shared<SharedModel>( Agent::Handle::open( name, request ) );
        Agent worker( shared, sessionFor(), TurnPriority::WhenIdle );
        Agent master( shared, sessionFor(), TurnPriority::First );

        std::atomic<int> worker_tokens{ 0 };
        std::mutex mutex;
        std::condition_variable reached;
        bool far_enough = false;

        Replies replies;

        std::thread worker_thread( [&]
            {
                replies.worker = wholeReply( worker.respond( kWorkerMessage, [&]( const AgentEvent& event )
                    {
                        if ( event.kind != AgentEvent::Kind::Token )
                            return;

                        if ( ++worker_tokens == kWorkerTokensBeforeTheMaster )
                        {
                            const std::lock_guard lock( mutex );
                            far_enough = true;
                            reached.notify_all();
                        }
                    } ) );

                // A reply shorter than the point the master waits for still lets the master go.
                const std::lock_guard lock( mutex );
                far_enough = true;
                reached.notify_all();
            } );

        {
            std::unique_lock lock( mutex );
            reached.wait( lock, [&] { return far_enough; } );
        }

        const auto sent = std::chrono::steady_clock::now();
        std::optional<std::chrono::steady_clock::time_point> first_token;

        replies.master = wholeReply( master.respond( kMasterMessage, [&]( const AgentEvent& event )
            {
                if ( event.kind == AgentEvent::Kind::Token && !first_token )
                    first_token = std::chrono::steady_clock::now();
            } ) );

        replies.worker_tokens_when_master_ended = worker_tokens.load();

        worker_thread.join();

        replies.worker_tokens = worker_tokens.load();
        replies.master_wait = first_token ? *first_token - sent : std::chrono::steady_clock::duration::zero();

        return replies;
    }

    inline void expectTheMasterGoesFirstAndNeitherReplyChanges( std::initializer_list<const char*> names, const RequestThatFits& fits )
    {
        const auto name = firstRunnable( names, fits );

        if ( !name )
        {
            GTEST_SKIP() << "none of this family's models is installed in " << ModelStore().root().string()
                << " and runnable on a device here at context " << kContextLength;
        }

        const auto request = fits( *name );

        // One model on the device at a time: each run opens it afresh, so both begin from the same caches.
        const Replies apart = oneAfterTheOther( *name, *request );
        const Replies together = overlapping( *name, *request );

        ASSERT_NE( apart.worker, wholeReply( Response{} ) ) << *name << ": the worker said nothing";
        ASSERT_NE( apart.master, wholeReply( Response{} ) ) << *name << ": the master said nothing";

        EXPECT_EQ( together.worker, apart.worker ) << *name << ": the worker's reply changed when the master went first";
        EXPECT_EQ( together.master, apart.master ) << *name << ": the master's reply changed when it went first";

        EXPECT_LT( together.worker_tokens_when_master_ended, together.worker_tokens )
            << *name << ": the worker finished before the master's reply ended -- the master did not go first";

        std::printf( "[ SHARED   ] %s: the master's first token %.0f ms after it sent, the worker at token %d of %d\n",
            name->c_str(), together.master_wait.count(), kWorkerTokensBeforeTheMaster, together.worker_tokens );
    }
}
