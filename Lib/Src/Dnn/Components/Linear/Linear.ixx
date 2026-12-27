/**
 * @file Linear.ixx
 * @brief Device-templated Linear (fully connected) component.
 */

export module Dnn.Components.Linear;

import std;
export import Dnn.Components.LinearConfig;

import Dnn.Component;
import Dnn.ComponentType;
import Dnn.Tensor;
import Dnn.ITensor;
import Dnn.TensorTypes;
import Dnn.TensorDataType;
import Dnn.TensorDataTypeTraits;
import Dnn.TensorOps;
import Dnn.Quantization.Weight.Policies;
import Compute.Device;
import Compute.DeviceAllocation;
import Compute.DeviceId;
import Compute.DeviceType;
import Compute.DeviceTypeTraits;
import Compute.ExecutionContextFactory;
import Compute.IExecutionContext;
import Compute.OperationType;
import Compute.OperationTraits;
import Compute.MemoryResource;
import Compute.CpuMemoryResource;
import Compute.Observation;

import Serialization.ModelArchive;
import Serialization.Mode;
import Serialization.Tensor;
import Serialization.Metadata;
import Serialization.SafeTensors;
import nlohmann.json;

import Dnn.TensorOps;
import Dnn.TensorHelpers;
import Logging.Logger;

namespace Mila::Dnn
{
    using namespace Mila::Dnn::Compute;
    using namespace Mila::Dnn::Serialization;
    using namespace Mila::Dnn::Quant::Weight;
    using json = nlohmann::json;

    /**
     * @brief Device-templated fully connected (linear) component.
     *
     * Delegates compute to a device-specific operation resolved at compile time via
     * OperationTraits<LinearOp, TDeviceType, TComputePrecision, TWeightQuant>. TWeightQuant
     * defaults to NoWeightQuant for unquantized paths.
     *
     * When TWeightQuant::kIsQuantized is true, the weight tensor is allocated at the
     * reduced-precision storage dtype (kWeightDtype = TWeightQuant::kStorageDtype) rather
     * than TComputePrecision. Per-channel FP32 scale factors (weight_scales_) are allocated
     * alongside the weight tensor and bound to the backend operation via setWeightScales()
     * before the first forward pass. The backend operation receives both the quantized weight
     * tensor and its scales and is responsible for dequantization during the GEMM.
     *
     * Weight quantization is performed once at model load time (quantize-on-load) during
     * loadParameter(). The source checkpoint blob is always at TComputePrecision.
     *
     * @tparam TDeviceType        Target device.
     * @tparam TComputePrecision  Activation and accumulation precision.
     * @tparam TWeightQuant       Weight quantization policy. Must satisfy WeightQuantPolicy.
     *                            Defaults to NoWeightQuant (identity -- no quantization).
     */
    export template<DeviceType TDeviceType, TensorDataType TComputePrecision, WeightQuantPolicy TWeightQuant = NoWeightQuant>
        requires PrecisionSupportedOnDevice<TComputePrecision, TDeviceType>
    class Linear : public Component<TDeviceType, TComputePrecision>
    {
    public:
        using ComponentBase = Component<TDeviceType, TComputePrecision>;
        using MR = typename DeviceTypeTraits<TDeviceType>::memory_resource;
        using TensorType = Tensor<TComputePrecision, MR>;
        using OpType = typename OperationTraits<OperationType::LinearOp, TDeviceType, TComputePrecision, TWeightQuant>::type;

        // LinearOpConcept<OpType, TensorType> is intentionally NOT enforced via static_assert
        // here. Placing a static_assert in the class template body forces MSVC to fully
        // instantiate OpType (including all member function bodies) before the CUDA execution
        // context is complete. A missing OperationTraits specialization already produces a hard
        // compile error on ::type -- that is the practical guard.

        static constexpr bool kIsQuantized = TWeightQuant::kIsQuantized;

        static constexpr TensorDataType kWeightDtype = kIsQuantized
            ? TWeightQuant::kStorageDtype : TComputePrecision;

        using WeightTensorType      = Tensor<kWeightDtype, MR>;
        using WeightScaleTensorType = Tensor<TWeightQuant::kScaleDtype, MR>;

        // Companion storage some quantized formats need beyond the packed weight and its
        // scales. Both are absent unless the policy declares them; see the companion-tensor
        // traits in Dnn.Quantization.Weight.Policies.
        using CodebookTensorType  = Tensor<TensorDataType::FP32, MR>;
        using HighBitPlaneTensorType = Tensor<TensorDataType::UINT8, MR>;

        /**
         * @brief Construct a Linear component.
         *
         * Constructs with a name and configuration. If `device_id` is provided,
         * the component creates and owns an ExecutionContext (standalone mode)
         * and registers it with the base Component via setExecutionContext().
         * If `device_id` is not provided, the component expects a shared
         * ExecutionContext to be provided later via setExecutionContext().
         *
         * @param name Component name.
         * @param config Layer configuration (validated on construction).
         * @param device_id Optional device identifier. When present the component
         *                  creates an owned ExecutionContext for the device.
         *
         * @throws std::invalid_argument if config is invalid or device type mismatches.
         * @throws std::runtime_error if ExecutionContext creation fails.
         */
        explicit Linear( const std::string& name, const LinearConfig& config, std::optional<DeviceId> device_id = std::nullopt )
            : ComponentBase( name ), config_( config )
        {
            config_.validate();

            if ( device_id.has_value() )
            {
                if ( device_id->type != TDeviceType )
                {
                    throw std::invalid_argument( "Linear: device type mismatch" );
                }

                owned_exec_context_ = createExecutionContext( device_id.value() );

                this->setExecutionContext( owned_exec_context_.get() );
            }
        }

        ~Linear() override = default;

        /**
         * @brief Perform forward pass: output = input * weight^T + bias.
         *
         * Delegates to the backend operation using the component-owned output buffer
         * allocated at build time. When the runtime input shape differs from the
         * build-time shape (e.g. a shorter decode sequence vs. the prefill shape),
         * a lightweight view over the output buffer is returned that reflects the
         * true output shape without reallocating device memory.
         *
         * @param input Input tensor (device-bound, rank >= 2). The last dimension
         *              must equal the configured input feature count.
         * @return      Reference to the output tensor or a shape-adjusted view of it.
         *
         * @throws std::runtime_error    if the component has not been built.
         * @throws std::invalid_argument if the input feature dimension does not match the config.
         */
        TensorType& forward( const TensorType& input )
        {
            if ( !this->isBuilt() )
            {
                throw std::runtime_error( "Linear must be built before calling forward." );
            }

            validateInputShape( input.shape() );

            operation_->forward( input, *output_ );

            auto input_shape = input.shape();

            TensorType* result = nullptr;

            // With an installed shared slot the raw output_ may be wider than the
            // result; always return the shape-adjusted view in that case.
            if ( !output_installed_ && input_shape == leading_shape_ )
            {
                result = output_.get();
            }
            else
            {
                auto output_shape = input_shape;
                output_shape.back() = config_.getOutputFeatures();
                result = &stableView( output_view_, *output_, output_shape );
            }

            this->publish( ComputePass::Forward, "output", *result );

            return *result;
        }

        /**
         * @brief Decode's arithmetic for each of up to 8 rows: output = input * weight^T + bias.
         *
         * Where forward() over several rows runs the prefill path, this runs every row as a decode does, with each
         * weight read once for all of them -- the multi-token decode a speculative verify needs (Gemma4Mtp.md 4.7).
         * Each row equals a one-row forward() to FP32 rounding.
         *
         * @param input Input tensor [..., in_features] of at most 8 rows.
         * @return      The output buffer, viewed at the input's leading shape.
         *
         * @throws std::invalid_argument for more than 8 rows, or an input feature mismatch.
         */
        TensorType& decode( const TensorType& input ) requires ( TDeviceType == DeviceType::Cuda || TDeviceType == DeviceType::Metal )
        {
            if ( !this->isBuilt() )
            {
                throw std::runtime_error( "Linear must be built before calling decode." );
            }

            validateInputShape( input.shape() );

            operation_->decode( input, *output_ );

            return decoded( input, config_.getOutputFeatures() );
        }

        /**
         * @brief The first @p outputs of one row's decode(), by the weight's first rows alone: for a head whose caller wants a
         *        part of the vocabulary.
         *
         * @param input   One row, [..., in_features].
         * @param outputs 1 to out_features.
         * @return        The output buffer's first values, [..., outputs]; bit for bit decode()'s.
         *
         * @throws std::invalid_argument for more than one row, or outputs the projection does not have.
         */
        TensorType& decodeFirst( const TensorType& input, dim_t outputs )
            requires ( ( TDeviceType == DeviceType::Cuda || TDeviceType == DeviceType::Metal ) && !HasCodebookTable<TWeightQuant> )
        {
            if ( !this->isBuilt() )
            {
                throw std::runtime_error( "Linear must be built before calling decodeFirst." );
            }

            validateInputShape( input.shape() );

            if ( input.size() != config_.getInputFeatures() || outputs < 1 || outputs > config_.getOutputFeatures() )
            {
                throw std::invalid_argument( std::format( "Linear '{}': the first {} outputs of {} values; one row of {} has {}",
                    this->getName(), outputs, input.size(), config_.getInputFeatures(), config_.getOutputFeatures() ) );
            }

            operation_->decodeFirst( input, *output_, outputs );

            return decoded( input, outputs );
        }

        /**
         * @brief decode() of the same rows through several projections: in one launch where the device has one for this
         *        weight format, which costs the small ones nothing beside the large, and one after another where it has none.
         *
         * @param input       Input tensor [..., in_features] of at most 8 rows.
         * @param projections Built projections of that input width on one context, no two with the same output slot.
         * @return            Each projection's output, in order: bit for bit its own decode()'s.
         */
        template<std::size_t kCount>
        static std::array<TensorType*, kCount> decodeTogether( const TensorType& input, const std::array<Linear*, kCount>& projections )
            requires ( TDeviceType == DeviceType::Cuda || TDeviceType == DeviceType::Metal )
        {
            std::array<TensorType*, kCount> results{};

            if constexpr ( requires { requires OpType::kDecodesTogether; } )
            {
                std::array<const OpType*, kCount> operations{};
                std::array<TensorType*, kCount> outputs{};

                for ( std::size_t i = 0; i < kCount; ++i )
                {
                    if ( !projections[ i ]->isBuilt() )
                        throw std::runtime_error( "Linear must be built before calling decodeTogether." );

                    projections[ i ]->validateInputShape( input.shape() );
                    operations[ i ] = projections[ i ]->operation_.get();
                    outputs[ i ] = projections[ i ]->output_.get();
                }

                OpType::decodeTogether( input, operations, outputs );

                for ( std::size_t i = 0; i < kCount; ++i )
                    results[ i ] = &projections[ i ]->decoded( input, projections[ i ]->config_.getOutputFeatures() );
            }
            else
            {
                for ( std::size_t i = 0; i < kCount; ++i )
                    results[ i ] = &projections[ i ]->decode( input );
            }

            return results;
        }

        /**
         * @brief Perform backward pass.
         *
         * Pre-zeros the component-owned input gradient buffer, then delegates to the
         * backend operation. The backend accumulates weight and bias gradients into the
         * buffers bound via setGradients() using += semantics; pre-zeroing ensures
         * clean gradient state across calls.
         *
         * Not supported on quantized paths (kIsQuantized == true) -- the backend
         * operation will throw std::logic_error if backward is attempted.
         *
         * @param input       Original forward-pass input tensor.
         * @param output_grad Upstream gradient tensor (same shape as the forward output).
         * @return            Reference to the component-owned input gradient tensor.
         *
         * @throws std::runtime_error if the component has not been built.
         * @throws std::runtime_error if called while in inference (eval) mode.
         */
        TensorType& backward( const TensorType& input, const TensorType& output_grad )
        {
            if ( !this->isBuilt() )
            {
                throw std::runtime_error( "Linear::backward: must be built" );
            }

            if ( this->isInferenceMode() )
            {
                throw std::runtime_error( "Linear::backward: must be in training mode" );
            }

            // Fail at the component boundary rather than deep in the backend: the
            // quantized operation throws unconditionally, which also left everything
            // below unreachable in that instantiation.
            if constexpr ( kIsQuantized )
            {
                throw std::logic_error( "Linear::backward: not supported on quantized weight paths" );
            }
            else
            {
                // Only the INPUT gradient is zeroed here, and the two kinds of gradient
                // buffer are why. Parameter gradients (weight, bias) deliberately
                // accumulate ACROSS backward calls -- that is what makes gradient
                // accumulation over micro-batches work -- and are cleared separately by
                // zeroGradients() between optimizer steps. The input gradient is per-call
                // and flows upstream, so it is cleared every time.
                //
                // CudaLinearOp matches that split: the weight-gradient GEMM runs with
                // beta = 1.0 (accumulate) while the input-gradient GEMM runs with
                // beta = 0.0 (assign), which makes this zeroing redundant on CUDA and
                // required on CPU.
                zero( *input_grad_ );

                operation_->backward( input, output_grad, *input_grad_ );

                return *input_grad_;
            }
        }

        void zeroGradients() override
        {
            if ( weight_grad_ )
            {
                zero( *weight_grad_ );
            }

            if ( config_.hasBias() && bias_grad_ )
            {
                zero( *bias_grad_ );
            }

            if ( input_grad_ )
            {
                zero( *input_grad_ );
            }
        }

        // ====================================================================
        // Serialization
        // ====================================================================

        /**
         * @brief Canonical parameter names, in the order save_() and loadParameter() use.
         */
        std::vector<std::string> getParameterNames() const override
        {
            std::vector<std::string> names{ "weight" };

            // Companions follow the weight and precede the bias, which is the order
            // saveFlatTensors() emits them in. The writer requires bodies in declaration
            // order, so the two must not drift.
            if constexpr ( HasCodebookTable<TWeightQuant> )
            {
                names.push_back( "weight_codebook" );
            }

            if constexpr ( HasHighBitPlane<TWeightQuant> )
            {
                names.push_back( "weight_high_plane" );
            }

            if ( hasBias() )
            {
                names.push_back( "bias" );
            }

            return names;
        }

        /**
         * @brief Save component state to a ModelArchive.
         *
         * Writes a "meta.json" blob with component type and name, a "config.json"
         * blob with input/output feature dimensions and bias flag, and raw tensor
         * blobs for each name in getParameterNames() under "tensors/".
         *
         * On CUDA devices each tensor is staged through a host buffer of the same dtype,
         * so the blob carries the parameter's own storage bytes. Refuses outright on the
         * quantized path -- see the body.
         *
         * @param archive ModelArchive to write to (scoped by caller).
         * @param mode    Serialization mode (currently unused; reserved for future use).
         */
        void save_( ModelArchive& archive, SerializationMode mode ) const override
        {
            (void)mode;

            // Quantized weights are packed storage plus a scale companion, and the archive
            // has no representation for that pairing. Quantization is applied on load for
            // inference; a checkpoint is written from the unquantized training path.
            if constexpr ( kIsQuantized )
            {
                throw std::runtime_error(
                    std::format( "Linear '{}': cannot serialize a quantized weight ({}); "
                        "checkpoints are written from the unquantized path",
                        this->getName(), tensorDataTypeToString( kWeightDtype ) ) );
            }
            else
            {
                SerializationMetadata meta;
                meta.set( "type", "Linear" )
                    .set( "version", std::int64_t( 1 ) )
                    .set( "name", this->getName() );

                archive.writeMetadata( "meta.json", meta );

                SerializationMetadata cfg;
                cfg.set( "input_features", config_.getInputFeatures() )
                    .set( "output_features", config_.getOutputFeatures() )
                    .set( "has_bias", config_.hasBias() );

                archive.writeMetadata( "config.json", cfg );

                for ( const auto& parameter_name : getParameterNames() )
                {
                    if ( parameter_name == "weight" && weight_ )
                    {
                        this->saveParameterToArchive( archive, parameter_name, *weight_ );
                    }
                    else if ( parameter_name == "bias" && bias_ )
                    {
                        this->saveParameterToArchive( archive, parameter_name, *bias_ );
                    }
                }
            }
        }

        /**
         * @brief Drive this Linear's tensors through one pass of a flat safetensors save.
         *
         * This is the path the archive cannot serve. A quantized weight is packed storage
         * plus a scale companion, and save_() refuses it outright because ModelArchive has
         * no representation for that pairing; the flat artifact expresses it as two sibling
         * tensors, which is what the ecosystem does and what the reader already handles.
         *
         * Declare and write share one ordered body because the writer requires bodies in
         * declaration order. Two separate walks could drift with no diagnostic until the
         * file failed to read back.
         *
         * The scales are emitted as "<prefix>.weight_scale" -- an underscore, not a dot.
         * parseParameterPath() splits a flat name on its LAST dot, so a dotted
         * "weight.scales" would resolve to a component named "<prefix>.weight", which does
         * not exist, and the artifact could be written but never read back. The underscore
         * also matches the compressed-tensors spelling, so the name is conventional as well
         * as loadable.
         *
         * They are deliberately absent from getParameterNames(): that vector is the join
         * between the archive's save_ and load_, and widening it would break the blob-count
         * invariant those rest on.
         *
         * @param writer Writer being driven.
         * @param prefix Fully qualified component path, e.g. "tf_layer_0.qkv_proj".
         * @param pass   Declare reserves byte ranges; Write streams bytes.
         */
        void saveFlatTensors(
            Serialization::SafeTensorsWriter& writer,
            const std::string& prefix,
            Serialization::TensorSavePass pass ) const override
        {
            // An installed weight is borrowed, not owned -- a tied lm_head shares the token
            // embedding table through a shared_ptr. Emitting it would write a byte-identical
            // second copy of the table (0.94 GB on Gemma 4 12B) and, on load, hand the head
            // its own storage instead of the donor's, re-allocating exactly what weight tying
            // exists to save. The source .bin omits a tied head for the same reason.
            const bool owns_weight = weight_ && !weight_installed_;

            if ( owns_weight )
            {
                this->saveParameterToWriter( writer, prefix + ".weight", *weight_, pass );
            }

            if constexpr ( kIsQuantized )
            {
                if ( owns_weight && weight_scales_ )
                {
                    this->saveParameterToWriter(
                        writer, prefix + ".weight_scale", *weight_scales_, pass );
                }
            }

            if constexpr ( HasCodebookTable<TWeightQuant> )
            {
                if ( owns_weight && weight_codebook_ )
                {
                    this->saveParameterToWriter(
                        writer, prefix + ".weight_codebook", *weight_codebook_, pass );
                }
            }

            if constexpr ( HasHighBitPlane<TWeightQuant> )
            {
                if ( owns_weight && weight_high_plane_ )
                {
                    this->saveParameterToWriter(
                        writer, prefix + ".weight_high_plane", *weight_high_plane_, pass );
                }
            }

            if ( bias_ )
            {
                this->saveParameterToWriter( writer, prefix + ".bias", *bias_, pass );
            }
        }

        // ====================================================================
        // Parameters and Gradients
        // ====================================================================

        dim_t parameterCount() const override
        {
            dim_t count = 0;

            if ( weight_ )
            {
                count += weight_->size();
            }

            if ( config_.hasBias() && bias_ )
            {
                count += bias_->size();
            }

            return count;
        }

        // ====================================================================
        // Component interface
        // ====================================================================

        const ComponentType getType() const override
        {
            return ComponentType::Linear;
        }

        DeviceId getDeviceId() const override
        {
            return this->getExecutionContext()->getDeviceId();
        }

        void synchronize() override
        {
            this->getExecutionContext()->synchronize();
        }

        std::string toString() const override
        {
            std::ostringstream oss;
            oss << "--------------------" << std::endl;
            oss << "Linear: " << this->getName() << std::endl;
            oss << "Input features: " << config_.getInputFeatures();
            oss << ", Output features: " << config_.getOutputFeatures() << std::endl;
            oss << "Device: " << deviceTypeToString( this->getDeviceType() ) << std::endl;
            oss << "Has Bias: " << (config_.hasBias() ? "Yes" : "No") << std::endl;
            oss << "Weight dtype: " << tensorDataTypeToString( kWeightDtype ) << std::endl;
            oss << "Quantized: " << (kIsQuantized ? "Yes" : "No") << std::endl;
            oss << "Parameter count: " << parameterCount() << std::endl;

            return oss.str();
        }

        bool hasBias() const noexcept
        {
            return config_.hasBias();
        }

        const LinearConfig& getConfig() const noexcept
        {
            return config_;
        }

        std::vector<ITensor*> getParameters() const override
        {
            std::vector<ITensor*> params;

            if ( weight_ )
            {
                params.push_back( weight_.get() );
            }

            if ( bias_ )
            {
                params.push_back( bias_.get() );
            }

            return params;
        }

        std::vector<ITensor*> getGradients() const override
        {
            std::vector<ITensor*> grads;

            if ( weight_grad_ )
            {
                grads.push_back( weight_grad_.get() );
            }

            if ( bias_grad_ )
            {
                grads.push_back( bias_grad_.get() );
            }

            return grads;
        }

        /**
         * @brief Load a named parameter from a serialized blob.
         *
         * Weight loading dispatches at compile time on kIsQuantized:
         *
         *   - Unquantized path (kIsQuantized == false): the blob is validated against
         *     TComputePrecision and copied directly into the weight tensor via
         *     loadParameterFromBlob.
         *
         *   - Quantized path (kIsQuantized == true): the blob dtype must be
         *     TComputePrecision (the full-precision source type). The backend operation's
         *     quantize() method performs per-channel absmax scale computation, quantizes
         *     weights from TComputePrecision to kWeightDtype (e.g. BF16 -> FP8_E4M3),
         *     and uploads both the quantized weights and FP32 scales to device.
         *     The weight_scales_ tensor was pre-allocated in initializeParameters() and
         *     its device pointer was already bound to the operation in onBuilding() via
         *     setWeightScales() -- quantize() writes directly into that allocation.
         *
         * Bias is always stored and loaded at TComputePrecision regardless of TWeightQuant.
         *
         * @param name Parameter name: "weight" or "bias".
         * @param blob Serialized tensor blob from WeightsReader.
         *
         * @throws std::invalid_argument if the blob dtype does not match the expected
         *         source precision, if the blob shape does not match the config, or if
         *         name is neither "weight" nor "bias".
         */
        void loadParameter( const std::string& name, const ITensorBlob& blob ) override
        {
            if ( name == "weight" )
            {
                const shape_t expected_shape{ config_.getOutputFeatures(), config_.getInputFeatures() };

                if constexpr ( HasCodebookTable<TWeightQuant> )
                {
                    // A codebook format has no quantize-on-load path at all: its codes
                    // index a table fitted offline against calibration data, which the
                    // weights alone cannot reconstruct, and data-free rounding at these
                    // bit widths destroys the model. So the branch below is not merely
                    // unused here -- these operations do not implement quantize(), and
                    // compiling a call to it is what this guard prevents.
                    if ( blob.getMetadata().dtype != kWeightDtype )
                    {
                        throw std::invalid_argument( std::format(
                            "Linear '{}': a codebook policy loads pre-packed codes only, but "
                            "the blob is {}; the artifact was not written for this policy",
                            this->getName(),
                            tensorDataTypeToString( blob.getMetadata().dtype ) ) );
                    }

                    this->loadParameterFromBlob( "weight", blob, *weight_, weight_->shape() );
                }
                else if constexpr ( kIsQuantized )
                {
                    // The blob says which kind of source this is, so no external flag is
                    // needed: storage dtype means the weights are already packed and the
                    // scales arrive as their own tensor; compute precision means a
                    // full-precision source that must be quantized here. Re-quantizing
                    // packed bytes would read nibbles as BF16 and produce a model that runs
                    // and is wrong, so the two must never be confused.
                    if ( blob.getMetadata().dtype == kWeightDtype )
                    {
                        // weight_->shape() and not expected_shape: a packed FP4 weight is
                        // physically [out, in/2], which is what the artifact recorded.
                        this->loadParameterFromBlob( "weight", blob, *weight_, weight_->shape() );
                    }
                    else
                    {
                        operation_->quantize( blob, *weight_, *weight_scales_, expected_shape );
                    }
                }
                else
                {
                    this->loadParameterFromBlob( "weight", blob, *weight_, expected_shape );
                }
            }
            else if ( name == "weight_scale" )
            {
                // Only a pre-quantized artifact carries this; quantize-on-load computes the
                // scales itself and never routes one here.
                if constexpr ( kIsQuantized )
                {
                    this->loadParameterFromBlob(
                        "weight_scale", blob, *weight_scales_, weight_scales_->shape() );

                    // quantize() derives further scalars from these scales (the FP8 sB
                    // reduction on the FP4 activation-prefill path). A pre-quantized load
                    // skips quantize(), so nothing else would ever compute them, and the
                    // dequant would divide by uninitialized device memory. The weights
                    // arrive before the scales, so both are present by now.
                    operation_->onQuantizedWeightsLoaded();
                }
                else
                {
                    throw std::invalid_argument( std::format(
                        "Linear '{}': received 'weight_scale' but this build is unquantized; "
                        "the artifact was written with weight quantization",
                        this->getName() ) );
                }
            }
            else if ( name == "weight_codebook" )
            {
                if constexpr ( HasCodebookTable<TWeightQuant> )
                {
                    this->loadParameterFromBlob(
                        "weight_codebook", blob, *weight_codebook_, weight_codebook_->shape() );

                    operation_->onQuantizedWeightsLoaded();
                }
                else
                {
                    throw std::invalid_argument( std::format(
                        "Linear '{}': received 'weight_codebook' but this policy decodes "
                        "without a table; the artifact was written for a codebook format",
                        this->getName() ) );
                }
            }
            else if ( name == "weight_high_plane" )
            {
                if constexpr ( HasHighBitPlane<TWeightQuant> )
                {
                    this->loadParameterFromBlob(
                        "weight_high_plane", blob, *weight_high_plane_, weight_high_plane_->shape() );

                    operation_->onQuantizedWeightsLoaded();
                }
                else
                {
                    throw std::invalid_argument( std::format(
                        "Linear '{}': received 'weight_high_plane' but this policy stores "
                        "every code bit in the primary tensor", this->getName() ) );
                }
            }
            else if ( name == "bias" )
            {
                if ( !hasBias() )
                {
                    return;
                }

                const shape_t expected_shape{ config_.getOutputFeatures() };
                this->loadParameterFromBlob( "bias", blob, *bias_, expected_shape );
            }
            else
            {
                throw std::invalid_argument( std::format(
                    "Linear '{}': unknown parameter '{}' "
                    "(expected 'weight', 'weight_scale' or 'bias')",
                    this->getName(), name ) );
            }
        }

        /**
         * @brief Replace the owned weight with a shared tensor (e.g. a tied lm_head
         *        sharing the token embedding table). See WeightTying.md.
         *
         * May be called BEFORE build (onBuilding then skips weight self-allocation and
         * wires the installed weight) or AFTER build (rebinds the live operation). The
         * former avoids allocating a weight that tying would immediately free.
         * Quantized instantiations must use the (weight, scales) overload -- a
         * quantized weight is meaningless without its dequantization scales.
         *
         * @param shared_weight Shared device tensor; must match the configured shape.
         */
        void installSharedWeight( std::shared_ptr<WeightTensorType> shared_weight )
        {
            if constexpr ( kIsQuantized )
            {
                throw std::logic_error( std::format(
                    "Linear '{}': a quantized tied lm_head requires the "
                    "installSharedWeight(weight, scales) overload",
                    this->getName() ) );
            }
            else
            {
                weight_ = std::move( shared_weight );
                weight_installed_ = true;

                if ( this->isBuilt() )
                    operation_->setParameters( weight_.get(), bias_.get() );
            }
        }

        /**
         * @brief Replace the owned weight and scales with shared tensors -- the tied
         *        quantized embedding/lm_head table (D4 Design B).
         *
         * The head's output channel is the vocabulary row the embedding gathers, and
         * both per-channel scales [out_features] and per-group scales
         * [out_features, in_features / group] follow it, so one weight tensor and one
         * scale tensor serve both consumers. A codebook policy carries a table and a
         * high-bit plane besides, which this overload cannot install, so it throws.
         *
         * @param shared_weight Shared quantized device tensor, at the policy's physical extent.
         * @param shared_scales Shared scale tensor, at the policy's scale dtype and extent.
         */
        void installSharedWeight(
            std::shared_ptr<WeightTensorType> shared_weight,
            std::shared_ptr<WeightScaleTensorType> shared_scales )
        {
            if constexpr ( kIsQuantized && !HasCodebookTable<TWeightQuant> )
            {
                weight_ = std::move( shared_weight );
                weight_scales_ = std::move( shared_scales );
                weight_installed_ = true;

                // Pre-build: onBuilding wires weight_/weight_scales_ after skipping self-
                // allocation. Post-build: rebind the live operation to the shared tensors.
                if ( this->isBuilt() )
                {
                    operation_->setParameters( weight_.get(), bias_.get() );
                    operation_->setWeightScales( weight_scales_.get() );
                }
            }
            else
            {
                throw std::logic_error( std::format(
                    "Linear '{}': installSharedWeight with scales requires a quantized lm_head "
                    "whose policy has no codebook",
                    this->getName() ) );
            }
        }

        /**
         * @brief Install a shared output slot (activation pooling).
         *
         * Must be called before build(): onBuilding then skips output self-allocation
         * after validating the slot's storage covers the build shape, and forward()
         * always returns a shape-adjusted view so a wider slot never leaks its
         * geometry to callers. Mirrors installSharedWeight; self-allocation remains
         * the default. The slot is owned and memory-accounted by the installer.
         */
        void installSharedOutput( std::shared_ptr<TensorType> output )
        {
            if ( this->isBuilt() )
                throw std::logic_error(
                    "Linear '" + this->getName() + "': installSharedOutput must be called before build()" );

            output_ = std::move( output );
            output_installed_ = true;
        }

        std::vector<const ITensor*> getOutputs() const override
        {
            if ( output_ == nullptr )
            {
                return {};
            }

            return { output_.get() };
        }

        std::vector<ObservableStage> getObservableStages() const override
        {
            return { { "output", ComputePassMask{ ComputePass::Forward } } };
        }

        MemoryStats getMemoryStats() const override
        {
            MemoryStats stats;

            if ( weight_ != nullptr )
            {
                stats.device_parameter_bytes += occupiedTensorBytes( *weight_ );
            }

            if ( weight_scales_ != nullptr )
            {
                stats.device_parameter_bytes += occupiedTensorBytes( *weight_scales_ );
            }

            // A codebook format's companions are allocations of their own, which getRequiredMemory()
            // already counts.
            if ( weight_codebook_ != nullptr )
            {
                stats.device_parameter_bytes += occupiedTensorBytes( *weight_codebook_ );
            }

            if ( weight_high_plane_ != nullptr )
            {
                stats.device_parameter_bytes += occupiedTensorBytes( *weight_high_plane_ );
            }

            if ( bias_ != nullptr )
            {
                stats.device_parameter_bytes += occupiedTensorBytes( *bias_ );
            }

            // An installed shared output slot is owned and counted by the installer.
            if ( output_ != nullptr && !output_installed_ )
            {
                stats.device_state_bytes += occupiedTensorBytes( *output_ );
            }

            if ( operation_ )
            {
                stats.device_scratch_bytes = occupiedDeviceBytes(
                    operation_->getScratchBytes(), allocationGranularity( this->getDeviceId() ) );
            }

            if ( input_grad_ != nullptr )
            {
                stats.device_gradient_bytes += occupiedTensorBytes( *input_grad_ );
            }

            if ( weight_grad_ != nullptr )
            {
                stats.device_gradient_bytes += occupiedTensorBytes( *weight_grad_ );
            }

            if ( bias_grad_ != nullptr )
            {
                stats.device_gradient_bytes += occupiedTensorBytes( *bias_grad_ );
            }

            return stats;
        }

        /**
         * @brief What onBuilding() would allocate for this context, without allocating.
         *
         * Mirrors initializeParameters() and onBuilding() below. The two must agree; the
         * drift gate in the test suite compares this against getMemoryStats() after a real
         * build. See Specifications/Dnn/Core/Components/MemoryFootprint.md section 7.
         */
        MemoryStats getRequiredMemory( const BuildContext& context ) const override
        {
            validateBuildContext( context );

            MemoryStats stats;

            const std::size_t granularity = context.getAllocationGranularity();
            const dim_t input_features = config_.getInputFeatures();
            const dim_t output_features = config_.getOutputFeatures();

            // An installed weight is REPORTED here, not skipped, even though
            // initializeParameters() will not allocate it. That matches getMemoryStats(),
            // which also reports it, and leaves the tying composite to subtract it exactly
            // once (Gemma.ixx). Hiding it at both levels would make a tied table vanish
            // from the model total instead of being counted a single time.
            if ( weight_installed_ && weight_ )
            {
                stats.device_parameter_bytes += occupiedDeviceBytes( weight_->getStorageSize(), granularity );

                if ( weight_scales_ )
                {
                    stats.device_parameter_bytes += occupiedDeviceBytes( weight_scales_->getStorageSize(), granularity );
                }
            }
            else
            {
                // Derived from the policy's storage width exactly as
                // initializeParameters() derives it -- the drift gate compares the two.
                // The storage dtype is UINT8 for the packed formats, so the packing must
                // be applied to the extent and not a second time on the dtype.
                const dim_t weight_cols = kIsQuantized
                    ? input_features * TWeightQuant::kStorageBitsPerElement / 8
                    : input_features;

                stats.device_parameter_bytes +=
                    context.occupiedParameterBytes( storageBytes<kWeightDtype>( output_features * weight_cols ) );

                if constexpr ( kIsQuantized )
                {
                    if constexpr ( TWeightQuant::kPerChannel )
                    {
                        stats.device_parameter_bytes +=
                            context.occupiedParameterBytes( storageBytes<TWeightQuant::kScaleDtype>( output_features ) );
                    }
                    else
                    {
                        const dim_t num_groups =
                            input_features / TWeightQuant::kQuantizationGroupSize;

                        stats.device_parameter_bytes += context.occupiedParameterBytes(
                            storageBytes<TWeightQuant::kScaleDtype>( output_features * num_groups ) );
                    }
                }

                // Companions, mirroring initializeParameters() -- the drift gate compares
                // this function against a real build.
                if constexpr ( HasCodebookTable<TWeightQuant> )
                {
                    stats.device_parameter_bytes += context.occupiedParameterBytes(
                        storageBytes<TensorDataType::FP32>( TWeightQuant::kCodebookEntries ) );
                }

                if constexpr ( HasHighBitPlane<TWeightQuant> )
                {
                    stats.device_parameter_bytes += context.occupiedParameterBytes(
                        storageBytes<TensorDataType::UINT8>( output_features * ( input_features / 8 ) ) );
                }
            }

            if ( config_.hasBias() )
            {
                stats.device_parameter_bytes +=
                    context.occupiedParameterBytes( storageBytes<TComputePrecision>( output_features ) );
            }

            // An installed shared output slot is owned and counted by the installer.
            if ( !output_installed_ && !context.hasInstalledOutput() )
            {
                shape_t output_shape = context.inputShape();
                output_shape.back() = output_features;

                stats.device_state_bytes +=
                    occupiedDeviceBytes( storageBytes<TComputePrecision>( elementCount( output_shape ) ), granularity );
            }

            if ( operation_ )
            {
                stats.device_state_bytes += operation_->getRequiredStateMemorySize( context );
                stats.device_scratch_bytes =
                    occupiedDeviceBytes( operation_->getRequiredScratchBytes( context ), granularity );
            }

            if ( context.isTrainingMode() )
            {
                stats.device_gradient_bytes +=
                    occupiedDeviceBytes( storageBytes<TComputePrecision>( elementCount( context.inputShape() ) ), granularity );

                stats.device_gradient_bytes +=
                    occupiedDeviceBytes( storageBytes<TComputePrecision>( output_features * input_features ), granularity );

                if ( config_.hasBias() )
                {
                    stats.device_gradient_bytes +=
                        occupiedDeviceBytes( storageBytes<TComputePrecision>( output_features ), granularity );
                }
            }

            return stats;
        }

    protected:

        void onExecutionContextSet() override
        {
            createOperation();
        }

        void onBuilding( const BuildContext& context ) override
        {
            validateBuildContext( context );

            const auto& input_shape = context.inputShape();

            initializeParameters( context );

            operation_->setParameters( weight_.get(), bias_.get() );

            if constexpr ( kIsQuantized )
            {
                operation_->setWeightScales( weight_scales_.get() );
            }

            if constexpr ( HasCodebookTable<TWeightQuant> )
            {
                // Borrowed, exactly as setParameters() and setWeightScales() borrow: the
                // component owns every parameter tensor and the operation caches pointers.
                operation_->setCodebookTensors(
                    weight_codebook_.get(),
                    HasHighBitPlane<TWeightQuant> ? weight_high_plane_.get() : nullptr );
            }

            operation_->build( context );

            auto device_id = this->getExecutionContext()->getDeviceId();

            shape_t output_shape = input_shape;
            output_shape.back() = config_.getOutputFeatures();

            if ( output_installed_ )
            {
                dim_t needed = 1;
                for ( auto d : output_shape )
                    needed *= d;

                if ( !output_ || output_->size() < needed )
                    throw std::invalid_argument(
                        "Linear '" + this->getName() + "': installed shared output slot is smaller than the build shape requires" );
            }
            else
            {
                output_ = std::make_shared<TensorType>( device_id, output_shape, this->getName() + ".output" );
            }

            if ( context.isTrainingMode() )
            {
                initializeGradients();
                operation_->setGradients( weight_grad_.get(), bias_grad_.get() );

                input_grad_ = std::make_unique<TensorType>( device_id, input_shape, this->getName() + ".input_grad" );
                zero( *input_grad_ );
            }
        }

        void onTrainingModeChanging( TrainingMode mode ) override
        {
            operation_->setTrainingMode( mode );

            if ( mode == TrainingMode::Eval )
            {
                operation_->clearGradients();

                if ( weight_grad_ )
                {
                    zero( *weight_grad_ );
                }

                if ( bias_grad_ )
                {
                    zero( *bias_grad_ );
                }
            }
            else
            {
                if ( weight_grad_ )
                {
                    operation_->setGradients( weight_grad_.get(), bias_grad_.get() );
                }
            }
        }

    private:

        LinearConfig config_;
        shape_t leading_shape_;

        std::unique_ptr<IExecutionContext> owned_exec_context_{ nullptr };
        std::shared_ptr<OpType> operation_{ nullptr };

        /// The first @p outputs a decode of @p input wrote, viewed at its leading shape and published.
        TensorType& decoded( const TensorType& input, dim_t outputs )
        {
            auto output_shape = input.shape();
            output_shape.back() = outputs;
            TensorType& result = stableView( output_view_, *output_, output_shape );

            this->publish( ComputePass::Forward, "output", result );

            return result;
        }

        // Weight storage dtype is kWeightDtype -- equals TComputePrecision on the unquantized
        // path; equals TWeightQuant::kStorageDtype (e.g. FP8_E4M3) on the quantized path.
        std::shared_ptr<WeightTensorType> weight_{ nullptr };

        // Per-channel FP32 absmax scales [output_features]. Non-null only on the quantized
        // path (kIsQuantized == true). Allocated in initializeParameters(), bound to the
        // backend operation in onBuilding() via setWeightScales(), and filled at load time
        // by operation_->quantize() inside loadParameter(). shared_ptr so a tied lm_head
        // can adopt the token embedding's row scales via installSharedWeight (D4 Design B).
        std::shared_ptr<WeightScaleTensorType> weight_scales_{ nullptr };

        // Companions for formats that need storage beyond the packed weight and its
        // scales. Non-null only when the policy declares the matching trait; unlike the
        // scales, nothing computes these at load time -- they arrive from the artifact,
        // because a calibrated codebook cannot be derived from the weights it encodes.
        std::shared_ptr<CodebookTensorType> weight_codebook_{ nullptr };
        std::shared_ptr<HighBitPlaneTensorType> weight_high_plane_{ nullptr };

        // Bias always stored at activation precision.
        std::shared_ptr<TensorType> bias_{ nullptr };

        std::shared_ptr<TensorType> weight_grad_{ nullptr };
        std::shared_ptr<TensorType> bias_grad_{ nullptr };

        // Self-allocated at build, or an installed shared slot (installSharedOutput)
        // that the component views a prefix of.
        std::shared_ptr<TensorType> output_{ nullptr };
        bool output_installed_{ false };
        // Set when a shared weight is installed (installSharedWeight). When installed BEFORE
        // build, onBuilding/initializeParameters skip weight self-allocation entirely.
        bool weight_installed_{ false };
        std::unique_ptr<TensorType> output_view_{ nullptr };
        std::unique_ptr<TensorType> input_grad_{ nullptr };

        void validateBuildContext( const BuildContext& context ) const
        {
            const auto& input_shape = context.inputShape();

            if ( input_shape.size() < 2 )
            {
                throw std::invalid_argument( std::format(
                    "Linear '{}': input must be at least rank 2, got rank {}",
                    this->getName(), input_shape.size() ) );
            }

            if ( input_shape.back() != config_.getInputFeatures() )
            {
                throw std::invalid_argument( std::format(
                    "Linear '{}': input features mismatch -- expected {}, got {}",
                    this->getName(), config_.getInputFeatures(), input_shape.back() ) );
            }
        }

        void validateInputShape( const shape_t& input_shape ) const
        {
            if ( input_shape.empty() )
            {
                throw std::invalid_argument( "Linear: input must have rank >= 1" );
            }

            if ( input_shape.back() != config_.getInputFeatures() )
            {
                throw std::invalid_argument(
                    std::format( "Linear: input feature dimension mismatch. Expected {}, got {}",
                        config_.getInputFeatures(), input_shape.back() ) );
            }
        }

        void initializeGradients()
        {
            auto device_id = this->getExecutionContext()->getDeviceId();

            if ( !weight_grad_ )
            {
                weight_grad_ = std::make_shared<TensorType>(
                    device_id, weight_->shape(), this->getName() + ".weight.grad" );
                zero( *weight_grad_ );
            }

            if ( config_.hasBias() && !bias_grad_ )
            {
                bias_grad_ = std::make_shared<TensorType>(
                    device_id, bias_->shape(), this->getName() + ".bias.grad" );
                zero( *bias_grad_ );
            }
        }

        void initializeParameters( const BuildContext& context )
        {
            std::int64_t input_features = config_.getInputFeatures();
            std::int64_t output_features = config_.getOutputFeatures();

            // A weight (and scales) installed before build -- a tied lm_head adopting the
            // token embedding table -- must NOT be self-allocated: that redundant weight is
            // exactly the ~1 GB FP8 load-time allocation tying would only free again.
            // weight_/weight_scales_ are already set; onBuilding wires them to the operation.
            // Only an (uncommon) bias on such a head still needs its own allocation.
            if ( weight_installed_ )
            {
                if ( config_.hasBias() )
                {
                    bias_ = this->template makeParameter<TensorType>(
                        context, shape_t{ output_features }, this->getName() + ".bias" );

                    if ( context.shouldInitializeParameters() )
                        zero( *bias_, this->getExecutionContext() );
                }

                return;
            }

            // The physical column count follows from the policy's storage width: FP8 and
            // unquantized formats are 8 or more bits per element and stay full width, the
            // nibble formats (INT4, FP4 E2M1) halve it, and a sub-4-bit format packs
            // further still. This used to read kPerChannel as a proxy for "nibble-packed",
            // which held only because every per-group policy in the tree happened to be
            // 4-bit -- a 2-bit policy would have allocated twice what it needs and failed
            // the shape check on load. getRequiredMemory() must derive it the same way.
            const std::int64_t weight_cols = kIsQuantized
                ? input_features * TWeightQuant::kStorageBitsPerElement / 8
                : input_features;

            weight_ = this->template makeParameter<WeightTensorType>(
                context, shape_t{ output_features, weight_cols }, this->getName() + ".weight" );

            if constexpr ( kIsQuantized )
            {
                if constexpr ( TWeightQuant::kPerChannel )
                {
                    // Per-channel: one scale per output channel -- shape [out_features].
                    weight_scales_ = this->template makeParameter<WeightScaleTensorType>(
                        context, shape_t{ output_features }, this->getName() + ".weight.scales" );
                }
                else
                {
                    // Per-group: one scale per (output channel, K-group) -- shape [out_features, K/group_size].
                    const std::int64_t num_groups = input_features / TWeightQuant::kQuantizationGroupSize;
                    weight_scales_ = this->template makeParameter<WeightScaleTensorType>(
                        context, shape_t{ output_features, num_groups }, this->getName() + ".weight.scales" );
                }
            }

            if constexpr ( HasCodebookTable<TWeightQuant> )
            {
                // One table per tensor, not per group -- it amortizes to nothing and is
                // what lets the format carry asymmetry without a zero point.
                weight_codebook_ = this->template makeParameter<CodebookTensorType>(
                    context, shape_t{ TWeightQuant::kCodebookEntries }, this->getName() + ".weight.codebook" );
            }

            if constexpr ( HasHighBitPlane<TWeightQuant> )
            {
                // One bit per element, byte-aligned per row -- its extent does NOT follow
                // kStorageBitsPerElement, which describes the primary tensor only.
                weight_high_plane_ = this->template makeParameter<HighBitPlaneTensorType>(
                    context, shape_t{ output_features, input_features / 8 }, this->getName() + ".weight.high_plane" );
            }

            if constexpr ( !kIsQuantized )
            {
                if ( context.shouldInitializeParameters() )
                {
                    xavier( *weight_, input_features, output_features, this->getExecutionContext() );
                }
            }

            if ( config_.hasBias() )
            {
                bias_ = this->template makeParameter<TensorType>(
                    context, shape_t{ output_features }, this->getName() + ".bias" );

                if ( context.shouldInitializeParameters() )
                {
                    zero( *bias_, this->getExecutionContext() );
                }
            }
        }

        /**
         * @brief Instantiate the backend compute operation via compile-time traits dispatch.
         *
         * OpType is resolved by OperationTraits at instantiation time -- no registry lookup,
         * no string key, no runtime hash map. A missing specialization is a compile error.
         */
        void createOperation()
        {
            operation_ = std::make_shared<OpType>(
                this->getExecutionContext(), config_ );

            if ( !operation_ )
            {
                throw std::runtime_error( "Linear: failed to create operation." );
            }
        }
    };
}
