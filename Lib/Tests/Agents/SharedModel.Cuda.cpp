/**
 * @file SharedModel.Cuda.cpp
 * @brief Two agents over one model on CUDA: the master goes first and neither reply changes (SharedModelChecks.h).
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
        /// The first CUDA device that holds the model at the test's context, or nothing.
        std::optional<Deployment::Request> cudaDeviceThatFits( const std::string& name )
        {
            for ( int device = 0; device < getDeviceCount( DeviceType::Cuda ); ++device )
            {
                Deployment::Request request;
                request.withAllowedDevices( DeviceId{ DeviceType::Cuda, device } ).withContextLength( kContextLength );

                if ( Agent::Handle::planFor( name, request ).has_value() )
                    return request;
            }

            return std::nullopt;
        }
    }

    TEST( SharedModelCuda, Gemma_TheMasterGoesFirstAndNeitherReplyChanges )
    {
        expectTheMasterGoesFirstAndNeitherReplyChanges( { "gemma-4-12b-it-fp4", "gemma-4-12b-it-q4_0" }, cudaDeviceThatFits );
    }

    TEST( SharedModelCuda, Llama_TheMasterGoesFirstAndNeitherReplyChanges )
    {
        expectTheMasterGoesFirstAndNeitherReplyChanges(
            { "Llama-3.1-8B-Instruct-fp4", "Llama-3.1-8B-Instruct-fp8", "Llama-3.2-3B-Instruct-bf16", "Llama-3.2-3B-Instruct-fp4" },
            cudaDeviceThatFits );
    }

    TEST( SharedModelCuda, Qwen_TheMasterGoesFirstAndNeitherReplyChanges )
    {
        expectTheMasterGoesFirstAndNeitherReplyChanges( { "Qwen3.8-27B-fp4", "qwen3.8-27b-fp4-cb3" }, cudaDeviceThatFits );
    }
}
