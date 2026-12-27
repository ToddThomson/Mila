/**
 * @file SharedModel.Metal.cpp
 * @brief Two agents over one model on Metal: the master goes first and neither reply changes (SharedModelChecks.h).
 */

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

import Mila;

#include "Agents/SharedModelChecks.h"

namespace Mila::Tests::AI
{
    using namespace SharedModelChecks;
    using namespace Mila::Dnn::Compute;

    namespace
    {
        /// The Mac's GPU, when it holds the model at the test's context.
        std::optional<Deployment::Request> metalDeviceThatFits( const std::string& name )
        {
            if ( getDeviceCount( DeviceType::Metal ) == 0 )
                return std::nullopt;

            Deployment::Request request;
            request.withAllowedDevices( DeviceId{ DeviceType::Metal, 0 } ).withContextLength( kContextLength );

            if ( Agent::Handle::planFor( name, request ).has_value() )
                return request;

            return std::nullopt;
        }
    }

    TEST( SharedModelMetal, Gemma_TheMasterGoesFirstAndNeitherReplyChanges )
    {
        expectTheMasterGoesFirstAndNeitherReplyChanges( { "gemma-4-12b-it-q4_0", "gemma-4-12b-it-fp4" }, metalDeviceThatFits );
    }

    TEST( SharedModelMetal, Llama_TheMasterGoesFirstAndNeitherReplyChanges )
    {
        expectTheMasterGoesFirstAndNeitherReplyChanges(
            { "Llama-3.1-8B-Instruct-fp4", "Llama-3.2-3B-Instruct-bf16", "Llama-3.2-3B-Instruct-fp4" }, metalDeviceThatFits );
    }
}
