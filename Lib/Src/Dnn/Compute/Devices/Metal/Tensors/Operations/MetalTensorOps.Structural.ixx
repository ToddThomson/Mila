/**
 * @file MetalTensorOps.Structural.ixx
 * @brief Splitting and repeating a Metal tensor along its last axis.
 */

export module Compute.MetalTensorOps:Structural;

import std;
import Compute.DeviceType;
import Compute.ExecutionContext;
import Compute.MetalExecutionContext;
import Compute.MetalKernelLibrary;
import Compute.MetalTensorDataTypeMap;
import Dnn.ITensor;
import Dnn.Tensor;
import Dnn.TensorDataType;
import Dnn.TensorDataTypeTraits;
import Dnn.TensorTypes;

namespace Mila::Dnn::Compute::Metal
{
    export struct StructuralOps
    {
        /// Encode [B, T, D0 + D1] into [B, T, D0] and [B, T, D1]. @throws std::invalid_argument When the shapes do not add up.
        template<TensorDataType TDataType, typename TMemoryResource>
            requires isValidTensor<TDataType, TMemoryResource>
        static void split(
            const Tensor<TDataType, TMemoryResource>& input,
            Tensor<TDataType, TMemoryResource>& output_a,
            Tensor<TDataType, TMemoryResource>& output_b,
            IExecutionContext* exec_context = nullptr )
        {
            splitInto( input, std::array<Tensor<TDataType, TMemoryResource>*, 2>{ &output_a, &output_b }, exec_context );
        }

        /// Encode [B, T, D0 + D1 + D2] into three tensors. @throws std::invalid_argument When the shapes do not add up.
        template<TensorDataType TDataType, typename TMemoryResource>
            requires isValidTensor<TDataType, TMemoryResource>
        static void split(
            const Tensor<TDataType, TMemoryResource>& input,
            Tensor<TDataType, TMemoryResource>& output_a,
            Tensor<TDataType, TMemoryResource>& output_b,
            Tensor<TDataType, TMemoryResource>& output_c,
            IExecutionContext* exec_context = nullptr )
        {
            splitInto( input, std::array<Tensor<TDataType, TMemoryResource>*, 3>{ &output_a, &output_b, &output_c }, exec_context );
        }

        /**
         * @brief Encode [..., D] into [..., count * D], each row written count times over: output[..., i * D + j] = input[..., j].
         *
         * @throws std::invalid_argument When the shapes differ before the last axis, or the output's is not a whole number of the input's.
         */
        template<TensorDataType TDataType, typename TMemoryResource>
            requires isValidTensor<TDataType, TMemoryResource>
        static void repeat(
            const Tensor<TDataType, TMemoryResource>& input,
            Tensor<TDataType, TMemoryResource>& output,
            IExecutionContext* exec_context = nullptr )
        {
            const shape_t& from = input.shape();
            const shape_t& to = output.shape();

            if ( from.empty() || from.size() != to.size() || !std::equal( from.begin(), from.end() - 1, to.begin() ) )
            {
                throw std::invalid_argument( "repeat: shapes must agree in every dimension but the last" );
            }

            if ( from.back() == 0 || to.back() % from.back() != 0 )
            {
                throw std::invalid_argument( std::format(
                    "repeat: output width {} is not a whole number of input widths {}", to.back(), from.back() ) );
            }

            if ( output.size() == 0 )
            {
                return;
            }

            if ( exec_context )
            {
                encodeRepeat( input, output, *validateExecutionContext_<DeviceType::Metal>( exec_context, "Metal repeat" ) );

                return;
            }

            MetalExecutionContext context( input.getDeviceId() );
            encodeRepeat( input, output, context );
            context.synchronize();
        }

    private:

        template<TensorDataType TDataType, typename TMemoryResource, std::size_t TOutputs>
        static void splitInto(
            const Tensor<TDataType, TMemoryResource>& input,
            const std::array<Tensor<TDataType, TMemoryResource>*, TOutputs>& outputs,
            IExecutionContext* exec_context )
        {
            const shape_t& shape = input.shape();

            if ( shape.size() != 3 )
            {
                throw std::invalid_argument( "split: all tensors must be rank-3" );
            }

            dim_t columns = 0;

            for ( const auto* const output : outputs )
            {
                const shape_t& part = output->shape();

                if ( part.size() != 3 || part[0] != shape[0] || part[1] != shape[1] )
                {
                    throw std::invalid_argument( "split: every output must match the input in B and T" );
                }

                columns += part[2];
            }

            if ( columns != shape[2] )
            {
                throw std::invalid_argument( "split: the outputs' last axes must add up to the input's" );
            }

            if ( exec_context )
            {
                encode( input, outputs, *validateExecutionContext_<DeviceType::Metal>( exec_context, "Metal split" ) );

                return;
            }

            MetalExecutionContext context( input.getDeviceId() );
            encode( input, outputs, context );
            context.synchronize();
        }

        template<TensorDataType TDataType, typename TMemoryResource, std::size_t TOutputs>
        static void encode(
            const Tensor<TDataType, TMemoryResource>& input,
            const std::array<Tensor<TDataType, TMemoryResource>*, TOutputs>& outputs,
            MetalExecutionContext& context )
        {
            const std::string kernel = std::format( "split_columns_{}", MetalTensorDataTypeMap<TDataType>::kernel_type );
            const void* const input_address = static_cast<const ITensor&>( input ).rawData();

            std::uint32_t first_column = 0;

            for ( auto* const output : outputs )
            {
                const auto columns = static_cast<std::uint32_t>( narrowToKernelIndex( output->shape()[2] ) );
                const std::array<std::uint32_t, 3> shape{
                    static_cast<std::uint32_t>( narrowToKernelIndex( input.shape()[2] ) ), first_column, columns };
                const std::array<const void*, 2> buffers{ input_address, static_cast<ITensor&>( *output ).rawData() };

                context.dispatch(
                    context.device().kernels().pipeline( kernel ), buffers, std::as_bytes( std::span( shape ) ),
                    static_cast<std::size_t>( narrowToKernelIndex( output->size() ) ) );

                first_column += columns;
            }
        }

        template<TensorDataType TDataType, typename TMemoryResource>
        static void encodeRepeat(
            const Tensor<TDataType, TMemoryResource>& input,
            Tensor<TDataType, TMemoryResource>& output,
            MetalExecutionContext& context )
        {
            const std::array<std::uint32_t, 2> shape{
                static_cast<std::uint32_t>( narrowToKernelIndex( input.shape().back() ) ),
                static_cast<std::uint32_t>( narrowToKernelIndex( output.shape().back() ) ) };
            const std::array<const void*, 2> buffers{
                static_cast<const ITensor&>( input ).rawData(), static_cast<ITensor&>( output ).rawData() };

            context.dispatch(
                context.device().kernels().pipeline( std::format( "repeat_columns_{}", MetalTensorDataTypeMap<TDataType>::kernel_type ) ),
                buffers, std::as_bytes( std::span( shape ) ), static_cast<std::size_t>( narrowToKernelIndex( output.size() ) ) );
        }
    };
}
