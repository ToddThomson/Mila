/**
 * @file WholeWeights.h
 * @brief Whether a weights file a test needs is there and whole, and what to print when it is not.
 *
 * Include it after `import Mila;`.
 */

#pragma once

#include <exception>
#include <filesystem>
#include <string>

namespace Mila::Tests::Common
{
    /**
     * @brief Why @p weights cannot be used, or an empty string when they can.
     *
     * A conversion that died leaves a file whose index is whole and whose tensors are not, so a test that asks only
     * whether the file exists fails in its load instead of skipping. Opening it reads the index and checks every
     * tensor against the file's size.
     */
    inline std::string missingWeights( const std::filesystem::path& weights )
    {
        if ( !std::filesystem::exists( weights ) )
            return "Not present: " + weights.string();

        try
        {
            Mila::Dnn::Serialization::WeightsReader reader( weights );
        }
        catch ( const std::exception& error )
        {
            return "Not usable: " + std::string( error.what() );
        }

        return {};
    }
}
