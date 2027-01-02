/**
 * @file Component.ixx
 * @brief Base component interface for Mila DNN components.
 *
 * Provides the abstract `Component` template defining the shared lifecycle,
 * parameter, execution mode, and introspection APIs used by all Mila modules.
 */

export module Dnn.Component;

import std;
export import :TrainingMode;
export import :BuildContext;
export import :MemoryStats;

import Dnn.ComponentType;
import Dnn.Tensor;
import Dnn.ITensor;
import Dnn.TensorDataType;
import Dnn.TensorDataTypeTraits;
import Dnn.TensorTypes;
import Compute.Device;
import Compute.DeviceId;
import Compute.DeviceType;
import Compute.CpuMemoryResource;
import Compute.DeviceTypeTraits;
import Compute.IExecutionContext;
import Compute.Observation;
import Serialization.Tensor;
import Serialization.ModelArchive;
import Serialization.SafeTensors;
import Serialization.Mode;

namespace Mila::Dnn
{
    using namespace Mila::Dnn::Compute;
    using namespace Mila::Dnn::Serialization;

    /**
     * @brief Abstract base class for neural network components.
     *
     * Component enforces a single ownership model: all components receive a
     * non-owning pointer to an IExecutionContext that is owned by the parent
     * (Network or test fixture). This ensures consistent resource sharing and
     * eliminates dual constructor patterns.
     *
     * ## Ownership model
     *
     * - Components NEVER own ExecutionContext.
     * - Parent (Network/CompositeComponent) owns and provides shared context.
     * - Tests explicitly create context and pass raw pointer to components.
     *
     * ## Component build lifecycle
     *
     * Components progress through a well-defined lifecycle. Each stage has
     * a single responsibility and a designated hook for subclass extension.
     *
     * ### Stage 1 -- Construction
     *
     * The component is constructed with its name and component config.
     * No device resources are allocated. No ExecutionContext is required.
     *
     * @code
     *   auto linear = std::make_unique<Linear>( "fc", config, context );
     * @endcode
     *
     * ### Stage 2 -- Build  [ onBuilding() ]
     *
     * build() is called with a BuildContext carrying the leading shape
     * { B, T, ... } and the ExecutionMode that governs buffer allocation.
     *
     * | Mode      | allocationSeqLen() | Gradient buffers    |
     * |-----------|--------------------|---------------------|
     * | Inference | 1                  | never allocated     |
     * | Training  | leading_shape[1]   | allocated on demand |
     *
     * Allocated in onBuilding():
     *   - output_         forward output buffer sized by allocationSeqLen()
     *   - decode_output_  decode output buffer (decode-capable components)
     *   - kv_cache_             KV cache (decode-capable components)
     *   - operation_ buffers    via operation_->build()
     *
     * NOT allocated in onBuilding():
     *   - gradient buffers      (deferred to first setEvaluation( false ))
     *   - backward state        (deferred to first setEvaluation( false ))
     *
     * The same BuildContext is cascaded unchanged through CompositeComponent
     * and Network to all child components.
     *
     * @code
     *   BuildContext config( shape_t{ batch_size, seq_length } );
     *   config.withExecutionMode( ExecutionMode::Training );
     *   model->build( config );
     * @endcode
     *
     * ### Stage 3 -- Evaluation mode  [ onEvaluationChanging() ]
     *
     * Only valid for Training-built components. setEvaluation( false ) triggers
     * gradient buffer allocation on the first call. Subsequent calls zero
     * existing buffers without reallocating. setEvaluation( true ) zeros
     * gradient buffers and disables the backward path.
     *
     * Allocated on first setEvaluation( false ):
     *   - input_grad_     input gradient buffer
     *   - weight_grad_          weight gradient buffer
     *   - bias_grad_            bias gradient buffer
     *
     * @code
     *   model->setEvaluation( true );    // suspend backward -- eval checkpoint
     *   generateSample( model );
     *   model->setEvaluation( false );   // resume training
     * @endcode
     *
     * ### Stage 4 -- Forward / Decode / Backward
     *
     * Not declared on this class. Each concrete component declares its own compute methods
     * with the arity its inputs need -- Linear's forward( input ), Residual's
     * forward( input_a, input_b ) -- and decode-capable components add decode(). Those
     * methods require build() to have completed, and backward() requires a component built
     * for ExecutionMode::Training.
     *
     * Runtime dimensions are read from the input tensor shape on each call.
     * No shape information is cached from build time beyond what is in
     * build_config_.
     *
     * ### Lifecycle invariants
     *
     *   build()                  requires ExecutionContext to be set
     *   setEvaluation()          requires build() to have completed
     *   setEvaluation()          requires ExecutionMode::Training
     *
     * ## Base class provides
     *
     * - build() / lifecycle management with protected onBuilding() hook
     * - execution mode query: isInferenceMode(), isTrainingMode()
     * - evaluation mode transitions with serialized onEvaluationChanging() hook
     * - parameter and gradient access
     * - synchronization and serialization
     * - short human-readable diagnostics via toString()
     *
     * @tparam TDeviceType Compile-time device identifier for this component.
     * @tparam TPrecision  Tensor data precision for this component.
     *
     * @par Trusted Collaborators
     * This class grants private access to:
     * - CompositeComponent: Parent components that manage child execution
     *   contexts and aggregate parameters from child components.
     * - Network: Top-level graph coordinator that collects parameters and
     *   gradients for optimization and serialization.
     */
    export template<DeviceType TDeviceType, TensorDataType TPrecision>
        requires PrecisionSupportedOnDevice<TPrecision, TDeviceType>
    class Component
    {
        template<DeviceType, TensorDataType>
        friend class CompositeComponent;

        template<DeviceType, TensorDataType>
        friend class Network;

    protected:

        /**
         * @brief Host memory a device-resident parameter stages through.
         *
         * Every serialization path here has to get device bytes somewhere the host can
         * read them. Naming the CUDA pinned resource directly would put a CUDA import in
         * an always-compiled core module, which a CPU-only build cannot satisfy -- the
         * backend axis belongs in DeviceTypeTraits, which is itself backend-gated.
         */
        using HostStagingMemoryResource = typename DeviceTypeTraits<TDeviceType>::host_staging_memory_resource;

        /// The device a tensor in HostReadableStagingMemoryResource is made on: this component's where the staging
        /// memory is its device's, the host where it is the host's own.
        DeviceId hostReadableStagingDeviceId() const
        {
            return HostReadableStagingMemoryResource<TDeviceType>::device_type == TDeviceType ? this->getDeviceId() : Device::Cpu();
        }

    public:

        /**
         * @brief Construct component with required name identifier.
         *
         * The name is used for identification, logging, and serialization.
         * Names must be valid identifiers: start with a letter, contain only
         * letters, digits, '.', '_', '-', and be 1-128 characters long.
         *
         * @param name Component name identifier (mandatory).
         *
         * @throws std::invalid_argument if name is not a valid identifier.
         */
        explicit Component( const std::string& name )
            : name_( validateName( name ) ), built_( false )
        {}

        virtual ~Component() = default;

        /**
         * @brief Build the component with the provided BuildContext (canonical overload).
         *
         * Validates the config, stores it as build_config_, then invokes the
         * onBuilding() hook for component-specific buffer allocation and
         * initialization.
         *
         * After onBuilding() returns without throwing, the component is marked
         * built and isBuilt() returns true. If onBuilding() throws, built_
         * remains false and build() may be retried -- but only if the
         * onBuilding() implementation leaves component state coherent on failure.
         *
         * The stored BuildContext is accessible to derived classes via the
         * protected build_config_ member throughout the component lifetime.
         *
         * @param context Build-time configuration carrying the leading shape
         *               { B, T, ... }, ExecutionMode, and optional
         *               micro-batching settings.
         *
         * @throws std::runtime_error    if the component is already built.
         * @throws std::runtime_error    if no ExecutionContext has been set.
         * @throws std::invalid_argument if config.validate() fails.
         * @throws Any exception from onBuilding().
         */
        virtual void build( const BuildContext& context ) final
        {
            if ( isBuilt() )
            {
                throw std::runtime_error( "Component already built. Cannot rebuild." );
            }

            if ( !hasExecutionContext() )
            {
                throw std::runtime_error(
                    std::format(
                        "Component::build: ExecutionContext must be set before building component '{}'",
                        getName() ) );
            }

            build_context_ = prepareBuildContext( context );

            onBuilding( build_context_ );

            verifyBuild();

            built_ = true;
        }

        /**
         * @brief Returns true if build() has completed successfully.
         */
        virtual bool isBuilt() const final
        {
            return built_;
        }

        /**
         * @brief Set the runtime behavioral mode for this Component.
         *
         * Toggles between Training and Eval behavioral states at runtime.
         * Only valid on Components built with RuntimeMode::Training --
         * throws if called on a Component built with RuntimeMode::Inference.
         *
         * ## State transitions
         *
         * | From     | To       | Effect                                      |
         * |----------|----------|---------------------------------------------|
         * | Training | Eval     | Gradients off, dropout off, running stats   |
         * | Eval     | Training | Gradients on, dropout on, batch stats       |
         *
         * Derived classes respond to the transition via the
         * onTrainingModeChanging() hook, called before the state is updated.
         *
         * @param mode TrainingMode::Normal or TrainingMode::Eval.
         * @throws std::runtime_error if the component is not built.
         * @throws std::runtime_error if built with RuntimeMode::Inference.
         */
        void setTrainingMode( TrainingMode mode )
        {
            ensureBuilt( "setTrainingMode" );

            if ( build_context_.isInferenceMode() )
            {
                throw std::runtime_error( std::format(
                    "Component::setTrainingMode: '{}' was built with RuntimeMode::Inference "
                    "and does not support TrainingMode transitions.", name_ ) );
            }

            std::lock_guard<std::mutex> lock( training_mode_mutex_ );

            if ( training_mode_ == mode )
            {
                return;
            }

            onTrainingModeChanging( mode );
            
            training_mode_ = mode;
        }

        /**
         * @brief The current runtime behavioral mode of this Component.
         *
         * Returns the current TrainingMode for Components built with
         * RuntimeMode::Training. For Components built with
         * RuntimeMode::Inference the return value is always
         * TrainingMode::Eval -- inference components never compute gradients.
         *
         * @return Current TrainingMode.
         */
        TrainingMode getTrainingMode() const noexcept
        {
            if ( build_context_.isInferenceMode() )
            {
                return TrainingMode::Eval;
            }

            return training_mode_;
        }

        RuntimeMode getRuntimeMode() const noexcept
        {
            return build_context_.getRuntimeMode();
        }

        bool isInferenceMode() const noexcept
        {
            return build_context_.isInferenceMode();
        }

        bool isTrainingMode() const noexcept
        {
            return build_context_.isTrainingMode();
        }

        // ====================================================================
        // Synchronization
        // ====================================================================

        /**
         * @brief Wait for outstanding device work submitted by this component.
         *
         * On CPU this may be a no-op. Use to ensure results are visible to
         * the host or to measure synchronous timings.
         */
        virtual void synchronize() = 0;

        // ====================================================================
        // Parameters and Gradients
        // ====================================================================

        /**
         * @brief Return number of trainable parameters.
         *
         * For leaf components this is the element count of owned parameter
         * tensors. CompositeComponent and Network implementations should
         * return the recursive aggregate across all children.
         */
        virtual dim_t parameterCount() const = 0;

        /**
         * @brief Clear all model-owned gradients for this component.
         *
         * Default implementation is a no-op. Composite components should
         * override to recurse to children. Leaf components should override
         * to zero their parameter and activation gradients using
         * device-aware helpers.
         */
        virtual void zeroGradients()
        {}

        // ====================================================================
        // Serialization
        // ====================================================================

        /**
         * @internal
         * @brief Persist this component into the provided archive.
         *
         * Contract:
         * - Write stable component metadata needed by an inference loader:
         *     - `type` (string): canonical component type name (e.g. "Linear").
         *     - `version` (int/string): component serialization format version.
         *     - optional `name` or path used by composite containers.
         * - Write `config` data containing all shape-affecting hyper-parameters
         *   (e.g. input/output sizes, bias flags). The inference loader must be
         *   able to construct an instance from these config values.
         * - Write all trainable and persistent tensors as named entries in a
         *   stable canonical order (e.g. "weight", "bias", "running_mean").
         *   Each tensor entry MUST include dtype and shape metadata plus raw
         *   bytes; avoid device-specific handles so archives are device-agnostic.
         * - Do NOT write optimizer state or transient training-only buffers;
         *   those belong in trainer checkpoints, not the inference artifact.
         *
         * Implementations should use the ModelArchive helpers to emit structured
         * component entries so composite components can save nested children
         * deterministically.
         *
         * Postcondition:
         * - Archive contains sufficient metadata and tensor blobs to allow an
         *   inference runtime to recreate the same component type and load its
         *   parameters on a possibly different device.
         *
         * Contract, enforced by the save traversal through
         * requireSerializableParameters(): a component reporting parameterCount() > 0
         * MUST name its parameters via getParameterNames() and write each one, using
         * saveParameterToArchive(). An empty body is correct only for a component with
         * no parameters. Writing nothing while owning weights produces an archive that
         * looks saved and is not.
         */
        virtual void save_( ModelArchive& archive, SerializationMode mode ) const = 0;

        /**
         * @brief Drive this component's tensors through one pass of a flat safetensors save.
         *
         * This is the path save_() cannot serve. A quantized weight is packed storage plus a
         * scale companion and ModelArchive has no representation for that pairing, so save_()
         * refuses it; the flat container expresses it as sibling tensors and this writes them.
         *
         * The vocabulary is the flat format's: a fully qualified dotted component path plus a
         * parameter name, exactly what loadParameters() parses on the way back in. Composites
         * contribute nothing themselves -- they recurse and extend the prefix -- so the emitted
         * set matches what the reader will route back through loadParameter().
         *
         * Concrete parameter types, not ITensor, on purpose: a type-erased walk would have to
         * ask at runtime whether a tensor's memory is host-accessible, and
         * MemoryResource::is_host_accessible is a compile-time constant. Keeping concrete types
         * here is what avoids widening an exported core type for a serialization concern.
         *
         * The default refuses rather than writing nothing. A component that owns parameters and
         * does not implement this would otherwise contribute silently to an artifact that loads,
         * runs, and produces garbage -- the same failure mode Phase 0 removed from save_().
         *
         * @param writer Writer being driven.
         * @param prefix Fully qualified component path, e.g. "tf_layer_0.qkv_proj".
         * @param pass   Declare reserves byte ranges; Write streams bytes in declaration order.
         */
        virtual void saveFlatTensors(
            Serialization::SafeTensorsWriter& writer,
            const std::string& prefix,
            Serialization::TensorSavePass pass ) const
        {
            (void)writer;
            (void)pass;

            if ( parameterCount() > 0 )
            {
                throw std::runtime_error(
                    std::format( "Component '{}' owns {} parameters but does not implement "
                        "saveFlatTensors()", prefix, parameterCount() ) );
            }
        }

        /**
         * @brief Restore this component's parameters from its archive scope.
         *
         * The inverse of save_(), and unlike save_() it is NOT pure virtual: the default
         * below is the whole implementation for every leaf that owns parameters. It walks
         * getParameterNames() -- the same vector save_() walked -- reads each blob back,
         * and hands it to loadParameter(), which already validates dtype and shape and
         * performs any conversion or device upload. The two directions cannot drift
         * because they iterate the same names.
         *
         * Restores into an ALREADY-CONSTRUCTED, ALREADY-BUILT graph. This is weight
         * restoration, not model reconstruction: the caller builds the same topology it
         * saved (from a config it supplies or reads separately) and then calls this.
         *
         * Composites override to recurse; a component with no parameters inherits an
         * empty loop and needs no override at all.
         *
         * @param archive Archive to read from, already scoped to this component.
         * @param mode    Serialization mode (accepted for symmetry with save_).
         *
         * @throws std::runtime_error if a named parameter has no blob in the archive.
         */
        virtual void load_( ModelArchive& archive, SerializationMode mode )
        {
            (void)mode;

            for ( const auto& parameter_name : getParameterNames() )
            {
                const std::string prefix = "tensors/" + parameter_name;

                // Named but absent means the archive and this build disagree about what
                // the component owns. Silently skipping would leave the parameter at its
                // initialized value, which reads as a converged model that is not one.
                if ( !archive.hasFile( prefix + "/data.bin" ) )
                {
                    throw std::runtime_error( std::format(
                        "Component '{}': archive has no blob for parameter '{}'",
                        getName(), parameter_name ) );
                }

                // The host writes the archive's bytes here, so the staging memory has to be host-readable: pinned on
                // CUDA, so copyFromBlob is a direct DMA with no driver staging copy, and the host's own memory where the
                // device's staging memory is not host-readable (the CPU, Metal).
                auto blob = readTensorBlob<HostReadableStagingMemoryResource<TDeviceType>>(
                    archive, prefix, getDeviceId().index );

                loadParameter( parameter_name, blob );
            }
        }

        // ====================================================================
        // State and Configuration
        // ====================================================================

        /**
         * @brief Get the component's name identifier.
         *
         * The name is used for logging, diagnostics, and serialization.
         *
         * @return Component full hierarchical path.
         */
        const std::string getName() const
        {
            return name_;
        }

        /**
         * @brief Get the component type identifier.
         *
         * Used for serialization and runtime type identification.
         *
         * @return Component type enum value.
         */
        virtual const ComponentType getType() const = 0;

        // ====================================================================
        // Device information and access
        // ====================================================================

        /**
         * @brief Get the compute device id associated with this component.
         *
         * Must return the device on which parameters and operations execute.
         */
        virtual DeviceId getDeviceId() const = 0;

        /**
         * @brief Compile-time device type for this component instance.
         */
        static constexpr DeviceType getDeviceType()
        {
            return TDeviceType;
        }

        /**
         * @brief Compile-time tensor precision for this component instance.
         */
        static constexpr TensorDataType getPrecision() noexcept
        {
            return TPrecision;
        }

        /**
         * @brief Return the current memory allocation breakdown for this component.
         *
         * Reflects allocations at the moment of the call. The returned stats
         * naturally track the component lifecycle:
         *
         *   After construction              -- nothing; construction allocates none
         *   After build( Inference )        -- parameters + T=1 state buffers
         *   After build( Training )         -- parameters + T=full state buffers
         *   After setTrainingMode( Train )  -- parameters + state + gradients
         *
         * For CompositeComponent and Network, the returned stats are the
         * recursive aggregate of all child components.
         *
         * May be called at any time -- no lifecycle preconditions.
         *
         * @return MemoryStats reflecting current allocations.
         */
        virtual MemoryStats getMemoryStats() const = 0;

        /**
         * @brief Report what build( context ) would allocate, without allocating it.
         *
         * The predictive counterpart to getMemoryStats(): what this component would
         * need against what it currently has. Called on a constructed but unbuilt
         * component, which is possible because construction commits no device memory
         * -- see Specifications/Dnn/Core/Components/MemoryFootprint.md.
         *
         * Implementations mirror their own onBuilding(), which is why the two take
         * the same BuildContext: an implementation cannot answer for a different
         * shape, runtime mode, or prefill size than the one build() would receive.
         *
         * Composites mirror whatever their getMemoryStats() twin does -- children,
         * plus directly-owned buffers, minus any pooling, output-sharing or weight-
         * tying correction. A plain sum over children overcounts wherever a buffer
         * is installed rather than self-allocated.
         *
         * @param context The context that would be passed to build().
         * @return MemoryStats the component would allocate.
         * @throws std::logic_error if this component has not implemented the contract.
         */
        virtual MemoryStats getRequiredMemory( [[maybe_unused]] const BuildContext& context ) const
        {
            // Not pure virtual only so the contract can land family by family. A default
            // returning zero would be a silent underestimate, and an underestimate is the
            // one failure direction this whole mechanism exists to prevent -- it reports
            // "fits" for a model that does not. Throwing makes an unconverted component
            // impossible to miss the first time a composite recurses into it.
            throw std::logic_error( std::format(
                "Component '{}': getRequiredMemory() is not implemented for this component type",
                getName() ) );
        }

        // ====================================================================
        // Operators
        // ====================================================================

        /**
         * @brief Stream output uses toString() to provide a human-readable
         *        description of the component.
         */
        friend std::ostream& operator<<( std::ostream& os, const Component& component )
        {
            os << component.toString();
            return os;
        }

        /**
         * @brief Produce a short, human-readable description of the component.
         *
         * Implementations should keep output concise and avoid throwing.
         */
        virtual std::string toString() const = 0;

        /**
         * @brief Load a parameter from serialized tensor data.
         *
         * Loads raw tensor bytes directly into an existing parameter tensor,
         * handling precision conversion and device upload as needed.
         *
         * The component validates that the blob's shape matches the parameter's
         * expected shape, then delegates to the backend to perform:
         * - Precision conversion (blob dtype -> parameter dtype)
         * - Device upload (CPU bytes -> target device)
         *
         * Takes the parameter name used to locate the target tensor, and a blob
         * holding serialized tensor metadata and raw bytes.
         *
         * An override passes a name it does not hold to this one, which refuses it.
         *
         * @throws std::runtime_error if the component has no parameter of that name.
         * @throws std::runtime_error if blob shape doesn't match parameter shape.
         */
        virtual void loadParameter(
            const std::string& name,
            const Serialization::ITensorBlob& /*blob*/ )
        {
            throw std::runtime_error(
                std::format( "Component '{}' has no parameter '{}'", getName(), name ) );
        }

        /**
         * @brief List all available parameter names for this component.
         *
         * Returns an empty vector by default. Leaf components with parameters
         * should override to return their canonical parameter name list in the
         * same stable order used by save_() and loadParameter().
         */
        virtual std::vector<std::string> getParameterNames() const
        {
            return {};
        }

        /**
         * @brief Verify this component can serialize whatever parameters it owns.
         *
         * getParameterNames() is the vocabulary shared by save_() and loadParameter().
         * A component that owns parameters but names none of them has no way to round-trip
         * them, and a save_() that silently writes nothing is indistinguishable from a
         * successful save -- which is how an archive missing most of a model's weights gets
         * reported as written. The save traversal calls this before each component so the
         * failure names the component instead of surfacing as a short archive.
         *
         * Virtual because a composite reports its children's parameters through
         * parameterCount() but names none of them itself -- the recursion checks each
         * child in turn, so CompositeComponent overrides this to a no-op.
         *
         * @throws std::runtime_error if the component has parameters but no names for them.
         */
        virtual void requireSerializableParameters() const
        {
            // REVIEW: This is currently a base class only method that either throws or doesn't!

            if ( parameterCount() > 0 && getParameterNames().empty() )
            {
                throw std::runtime_error(
                    std::format(
                        "Component '{}' owns {} parameter elements but implements no "
                        "getParameterNames(), so it cannot be serialized",
                        getName(), parameterCount() ) );
            }
        }

        /**
         * @brief Return non-owning pointers to parameter tensors.
         *
         * The returned tensor pointers remain valid for the lifetime of the
         * component. Order should be canonical (weights before biases).
         */
        virtual std::vector<ITensor*> getParameters() const = 0;

        /**
         * @brief Return non-owning pointers to parameter gradient tensors.
         *
         * Gradient buffers are allocated only when the component is built in
         * training mode, so a component built for inference returns an empty
         * vector. Stateless components return empty in either mode. This is the
         * accessor counterpart to getParameters() and does not throw on mode.
         *
         * @return Vector of gradient pointers; empty when built for inference.
         * @throws std::runtime_error if called before the component has been built.
         */
        virtual std::vector<ITensor*> getGradients() const = 0;

        // ====================================================================
        // Observation -- Specifications/Dnn/Compute/Observability.md
        // ====================================================================

        /**
         * @brief Return non-owning pointers to the tensors this component produces.
         *
         * The counterpart to getParameters(): that reports what a component HOLDS, this
         * reports what it PRODUCES. Tensors are the built allocations, so their extents are
         * the ceiling a forward pass may narrow within -- an observer wanting the live value
         * of a particular call receives it through publication instead.
         *
         * An empty result means the component does not describe itself. That absence cannot
         * be mistaken for a finding -- a view renders no row for it -- so no distinction
         * beyond empty is offered.
         *
         * @return Vector of output pointers; empty before build, and for undescribed components.
         */
        virtual std::vector<const ITensor*> getOutputs() const
        {
            return {};
        }

        /**
         * @brief Stages this component publishes, and the passes each is published on.
         *
         * Lets a caller tell an uninstrumented component from a clean one before running
         * anything. The pass qualifier is load-bearing rather than decorative: the stage set
         * genuinely differs by pass, since a prefill can produce intermediates its decode
         * never materializes.
         *
         * @return Vector of stages; empty for components that publish nothing.
         */
        virtual std::vector<ObservableStage> getObservableStages() const
        {
            return {};
        }

        /**
         * @brief Select which passes this component publishes on.
         *
         * Set by the attach walk, which resolves an observer's path pattern and pass filter
         * exactly once, so publication tests a mask instead of matching a path per call.
         * An empty mask -- the default -- publishes nothing.
         */
        void setObservedPasses( Compute::ComputePassMask passes ) noexcept
        {
            observed_passes_ = passes;
        }

        /**
         * @brief Get the shared execution context.
         *
         * Public because the context is the seam through which a caller reaches capabilities
         * the component itself does not re-expose: constructing model-level orchestrator
         * tools on the network's context (TokenSampler), and installing an activation
         * observer (see IExecutionContext::setActivationObserver). Derived classes use it to
         * query device information, create tensors on the correct device, pass it to backend
         * operations, and synchronize device work.
         *
         * @return Non-owning pointer to execution context (guaranteed non-null).
         *
         * @throws std::runtime_error if context has not been set.
         */
        IExecutionContext* getExecutionContext() const
        {
            if ( !exec_context_ )
            {
                throw std::runtime_error(
                    std::format(
                        "Component::getExecutionContext: context not set for component '{}'. "
                        "Call setExecutionContext() before accessing the context.",
                        getName() ) );
            }

            return exec_context_;
        }

        [[nodiscard]] Compute::ComputePassMask getObservedPasses() const noexcept
        {
            return observed_passes_;
        }

    protected:

        /**
         * @brief Publish one activation to the observer, if this pass is being observed.
         *
         * Call after the value is produced and before anything can overwrite it, passing the
         * tensor that actually carries this call's result -- a narrowed view rather than the
         * built allocation, where the two differ.
         *
         * Does NOT synchronize. The observer receives a borrowed tensor, valid for the
         * duration of the call and ordered on this component's stream rather than valid on
         * the host; synchronizing here would change what is being observed.
         */
        void publish( Compute::ComputePass pass, std::string_view stage, const ITensor& value ) const
        {
            if ( !observed_passes_.contains( pass ) )
            {
                return;
            }

            if ( exec_context_ == nullptr )
            {
                return;
            }

            const auto& observer = exec_context_->getActivationObserver();

            if ( observer )
            {
                observer( getName(), pass, stage, value );
            }
        }

        // REVIEW: Does build_config_ need to be protected given our new access methods?

        /**
         * @brief The BuildContext stored at build time.
         *
         * Available to derived classes throughout the component lifetime --
         * in onBuilding(), onEvaluationChanging(), the compute methods a derived component
         * declares, and any other method that needs build-time configuration.
         *
         * Key uses:
         * - build_config_.allocationSeqLen() -- use when sizing output buffers
         *   in onBuilding(). Returns 1 for Inference, leading_shape[1] for Training.
         * - build_config_.isInference() / isTrainingMode() -- query the policy.
         * - build_config_.batchSize() -- the batch dimension.
         *
         * Initialized to a placeholder before build() completes. Only valid
         * after isBuilt() returns true.
         */
        BuildContext build_context_{ shape_t{ 1 }, RuntimeMode::Training };

        /**
         * @brief Set the execution context for this component.
         *
         * Establishes the device and execution environment. Can only be called
         * once -- the execution context is immutable after setting.
         *
         * **One context, one model tree.** A context is reachable only by the tree that
         * owns it: every network mints its own from a DeviceId, this setter is protected so
         * nothing outside can inject one, and it throws rather than accept a second. That is
         * a contract, not an artifact of how the constructors happen to be written today.
         *
         * It has to be stated because observation rides on the context
         * (Specifications/Dnn/Compute/Observability.md 6.3): an observer is installed on the context and
         * every component in the tree publishes through it. An overload accepting an
         * existing context -- a reasonable thing to want, for a CUDA stream shared between
         * two models -- would therefore also merge their observation scopes, and a caller
         * watching one model would silently receive the other's activations. A shared stream
         * must be introduced some other way. A standalone component creates its own context
         * and is its own observation scope, which is the right answer for a component under
         * test.
         *
         * Called by:
         * - The component itself (standalone mode with owned context)
         * - Parent composite when adding child (shared context mode)
         * - ComponentFactory during deserialization
         *
         * After setting the context, the onExecutionContextSet() hook is
         * invoked to allow the component to perform context-dependent
         * initialization.
         *
         * @param context Non-owning pointer to execution context (must be non-null).
         *
         * @throws std::invalid_argument if context is null.
         * @throws std::runtime_error    if context has already been set.
         * @throws std::invalid_argument if context device type doesn't match TDeviceType.
         * @throws std::runtime_error    if onExecutionContextSet() throws; context
         *                               is restored to nullptr on failure.
         */
        void setExecutionContext( IExecutionContext* context )
        {
            if ( !context )
            {
                throw std::invalid_argument(
                    std::format(
                        "Component::setExecutionContext: context cannot be null for component '{}'",
                        getName() ) );
            }

            if ( exec_context_ )
            {
                throw std::runtime_error(
                    std::format(
                        "Component::setExecutionContext: context already set for component '{}'. "
                        "ExecutionContext is immutable after initial assignment.",
                        getName() ) );
            }

            DeviceId device_id = context->getDeviceId();

            if ( device_id.type != TDeviceType )
            {
                throw std::invalid_argument(
                    std::format(
                        "Component::setExecutionContext: device type mismatch for component '{}'. "
                        "Expected {}, but context has device type {}",
                        getName(),
                        deviceTypeToString( TDeviceType ),
                        deviceTypeToString( device_id.type ) ) );
            }

            exec_context_ = context;

            try
            {
                onExecutionContextSet();
            }
            catch ( const std::exception& e )
            {
                exec_context_ = nullptr;

                throw std::runtime_error(
                    std::format(
                        "Component::setExecutionContext: onExecutionContextSet() failed for component '{}': {}",
                        getName(), e.what() ) );
            }
        }

        /**
         * @brief Check if execution context has been set.
         *
         * @return true if context is set, false otherwise.
         */
        bool hasExecutionContext() const noexcept
        {
            return exec_context_ != nullptr;
        }

        /**
         * @brief Lifecycle hook: Called immediately after ExecutionContext is set.
         *
         * Override this to perform initialization that requires a valid
         * ExecutionContext. At the time this is called, getExecutionContext()
         * is guaranteed to return a valid context.
         *
         * Common uses:
         * - Composite components: Create and configure child components.
         * - Device resource allocation: Query device capabilities.
         *
         * Default implementation does nothing.
         *
         * @throws Any exception thrown will cause setExecutionContext() to fail
         *         and restore the component to a "context not set" state.
         */
        virtual void onExecutionContextSet()
        {}

        /**
         * @brief Hook invoked by build() to allocate component buffers.
         *
         * Receives the stored BuildContext. Implementations must use
         * config.allocationSeqLen() when sizing output buffers -- this is
         * the single call that makes Inference and Training allocate the
         * correct buffer sizes automatically without per-component logic.
         *
         * @code
         *   // Example -- Linear component:
         *   shape_t out_shape =
         *   {
         *       config.batchSize(),
         *       config.allocationSeqLen(),   // 1 for Inference, T for Training
         *       config_.getOutputFeatures()
         *   };
         *   output_ = std::make_unique<TensorType>( device, out_shape,
         *       this->getName() + ".output" );
         * @endcode
         *
         * The default implementation forwards to the legacy
         * onBuilding( const shape_t& ) overload for backwards compatibility.
         * New components should override this overload directly.
         *
         * @note Do not call build() or onBuilding() from within this hook.
         * @note Implementations should either succeed fully or leave no partial
         *       state, as a failed build() may be retried.
         *
         * Takes the build-time configuration; use its allocationSeqLen() to obtain
         * the correct output buffer sequence dimension.
         */
        virtual void onBuilding( const BuildContext& /*config*/ )
        {
        }

        /**
         * @brief Hook that may extend the context build() hands onBuilding(), before anything is allocated.
         *
         * A composite that owns its children's parameter arena returns the context carrying it
         * (MemoryFootprint.md 11.8.1). The default returns the context unchanged.
         */
        virtual BuildContext prepareBuildContext( const BuildContext& context )
        {
            return context;
        }

        /**
         * @brief Hook called after onBuilding() returns, to check what it built. The default checks nothing.
         */
        virtual void verifyBuild() const
        {
        }

        /**
         * @brief Allocate one parameter tensor: placed in the context's arena when it carries one, alone otherwise.
         *
         * Every parameter a component prices through BuildContext::occupiedParameterBytes() is allocated here, so
         * pricing and building agree on where it lives.
         */
        template<typename TTensor>
        std::shared_ptr<TTensor> makeParameter( const BuildContext& context, const shape_t& shape, std::string name ) const
        {
            return std::make_shared<TTensor>(
                this->getExecutionContext()->getDeviceId(), shape, std::move( name ), context.getParameterArena() );
        }

        /**
         * @brief Hook called before TrainingMode transitions.
         *
         * Called by setTrainingMode() after validation and lock acquisition,
         * before the internal state is updated. Derived classes override to
         * respond to the transition -- e.g. zeroing gradient buffers on
         * transition to Eval, or re-enabling dropout on transition to Training.
         *
         * The default implementation is a no-op.
         *
         * Takes the incoming TrainingMode.
         */
        virtual void onTrainingModeChanging( TrainingMode /*mode*/ )
        {}

        /**
         * @brief Load a tensor blob into a parameter tensor with validation.
         *
         * Validates dtype and shape match then copies blob data into the tensor. An FP16 parameter
         * also takes BF16, converted here: no published model stores FP16 (MetalBackend.md section 5).
         * Intended for use in loadParameter() overrides.
         *
         * @param param_name  Parameter name (used in error messages).
         * @param blob        Source tensor blob from the model archive.
         * @param target      Destination tensor (must be initialized).
         * @param expected_shape Expected tensor shape for validation.
         *
         * @throws std::invalid_argument if dtype or shape mismatch, or a BF16 value FP16 cannot hold.
         */
        template<TensorDataType TParameterPrecision, typename TMemoryResource>
        void loadParameterFromBlob(
            const std::string& param_name,
            const Serialization::ITensorBlob& blob,
            Tensor<TParameterPrecision, TMemoryResource>& target,
            const shape_t& expected_shape )
        {
            constexpr bool reads_bf16_as_fp16 = TParameterPrecision == TensorDataType::FP16;
            const bool converts = reads_bf16_as_fp16 && blob.getMetadata().dtype == TensorDataType::BF16;

            if ( blob.getMetadata().dtype != TParameterPrecision && !converts )
            {
                throw std::invalid_argument(
                    std::format( "Parameter '{}' dtype mismatch. Expected {}, got {}",
                        param_name,
                        tensorDataTypeToString( TParameterPrecision ),
                        tensorDataTypeToString( blob.getMetadata().dtype)));
            }

            if ( blob.getMetadata().shape != expected_shape )
            {
                throw std::invalid_argument(
                    std::format( "Component '{}' parameter '{}' shape mismatch. Expected {}, got {}",
                        getName(),
                        param_name,
                        shapeToString( expected_shape ),
                        shapeToString( blob.getMetadata().shape)));
            }

            if constexpr ( reads_bf16_as_fp16 )
            {
                if ( converts )
                {
                    copyFromBlobWithConversion<TensorDataType::BF16>( blob, target );

                    return;
                }
            }

            copyFromBlob( blob, target );
        }

        /**
         * @brief Write one parameter tensor into the archive under "tensors/<name>".
         *
         * The save counterpart to loadParameterFromBlob(). Serialization moves the
         * parameter's bytes as stored -- the archive records the tensor's own dtype, and
         * any precision conversion happens on the way back in through loadParameter().
         *
         * A device-resident parameter is staged through a host tensor of the SAME dtype.
         * Widening to FP32 here would pair a byte count derived from the device dtype with
         * a buffer holding a wider one, writing a fraction of the staged bytes under the
         * wrong type label. Same-dtype staging constrains the staging memory -- see the
         * comment on the device branch.
         *
         * @param archive        Archive to write into, already scoped to this component.
         * @param parameter_name Canonical name from getParameterNames().
         * @param parameter      Parameter tensor to serialize.
         */
        template<TensorDataType TParameterPrecision, typename TMemoryResource>
        void saveParameterToArchive(
            ModelArchive& archive,
            const std::string& parameter_name,
            const Tensor<TParameterPrecision, TMemoryResource>& parameter ) const
        {
            TensorMetadata meta;
            meta.dtype = parameter.getDataType();
            meta.shape = parameter.shape();
            // The tensor's own bytes: getStorageSize() is the whole buffer's, which a view is only part of.
            meta.total_bytes = storageBytes<TParameterPrecision>( parameter.size() );

            const std::string prefix = "tensors/" + parameter_name;

            if constexpr ( TMemoryResource::is_host_accessible )
            {
                writeTensorBlob( archive, prefix, meta, parameter.rawData(), meta.total_bytes );
            }
            else
            {
                // Pinned, not CpuMemoryResource: every reduced precision Mila trains or
                // serves in (BF16, FP16, FP8, FP4) is is_device_only, so isValidTensor
                // rejects Tensor<TParameterPrecision, CpuMemoryResource> outright. Pinned
                // memory is both host- and device-accessible, so it satisfies the constraint
                // while staying readable here -- and it is the same staging memory the load
                // direction uses in WeightsReader.
                Tensor<TParameterPrecision, HostStagingMemoryResource> staged_parameter(
                    parameter.getDeviceId(), parameter.shape() );

                // copy() synchronizes the D2H path itself, so the bytes are present before
                // writeTensorBlob reads them.
                copy( parameter, staged_parameter );

                writeTensorBlob( archive, prefix, meta, staged_parameter.rawData(), meta.total_bytes );
            }
        }

        /**
         * @brief Drive one parameter through one pass of a flat safetensors save.
         *
         * The flat artifact is keyed by dotted tensor name, not by archive scope, so the
         * caller supplies the fully qualified name rather than a prefix plus a convention.
         *
         * Device parameters stage through PINNED host memory of the same dtype for the
         * same reason saveParameterToArchive does: every reduced precision Mila serves in
         * is is_device_only, so Tensor<TParameterPrecision, CpuMemoryResource> is not a
         * valid template-id. The staging tensor is scoped to the write so only one
         * parameter is resident at a time, which is what makes a 22 GB model writable.
         *
         * @param writer    Writer being driven.
         * @param flat_name Fully qualified tensor name.
         * @param parameter Parameter tensor.
         * @param pass      Declare reserves the byte range; Write streams the bytes.
         */
        template<TensorDataType TParameterPrecision, typename TMemoryResource>
        void saveParameterToWriter(
            Serialization::SafeTensorsWriter& writer,
            const std::string& flat_name,
            const Tensor<TParameterPrecision, TMemoryResource>& parameter,
            Serialization::TensorSavePass pass ) const
        {
            if ( pass == Serialization::TensorSavePass::Declare )
            {
                writer.declareTensor( flat_name, parameter.getDataType(), parameter.shape() );

                return;
            }

            // The tensor's own bytes: getStorageSize() is the whole buffer's, which a view is only part of.
            const std::size_t bytes = storageBytes<TParameterPrecision>( parameter.size() );

            if constexpr ( TMemoryResource::is_host_accessible )
            {
                writer.writeTensorData( flat_name, parameter.rawData(), bytes );
            }
            else
            {
                Tensor<TParameterPrecision, HostStagingMemoryResource> staged_parameter(
                    parameter.getDeviceId(), parameter.shape() );

                // copy() synchronizes the D2H path itself, so the bytes are present before
                // the writer reads them.
                copy( parameter, staged_parameter );

                writer.writeTensorData( flat_name, staged_parameter.rawData(), bytes );
            }
        }

    private:

        std::string name_;
        IExecutionContext* exec_context_{ nullptr };

        // Which passes publish(). Set by the attach walk; empty means publish nothing.
        Compute::ComputePassMask observed_passes_{};
        bool built_{ false };
        TrainingMode training_mode_{ TrainingMode::Normal };
        std::mutex training_mode_mutex_;

        /**
         * @brief Throws if the component has not yet been built.
         *
         * Used as a precondition guard in public methods that require
         * build() to have completed.
         *
         * @param method Caller name for the error message.
         *
         * @throws std::runtime_error if !built_.
         */
        void ensureBuilt( const char* method ) const
        {
            if ( !built_ )
            {
                throw std::runtime_error(
                    std::format( "Component::{}: component '{}' must be built first",
                        method, getName() ) );
            }
        }

        /**
         * @brief Validates the component name.
         *
         * Enforces identifier rules: must start with a letter and contain only
         * letters, digits, '.', '_', '-' with length between 1 and 128 characters.
         *
         * @param name Name to validate.
         *
         * @throws std::invalid_argument if name is not a valid identifier.
         */
        static const std::string& validateName( const std::string& name )
        {
            if ( !isIdentifier( name ) )
            {
                throw std::invalid_argument(
                    std::format(
                        "Component: invalid name '{}'. Name must start with a letter and contain only "
                        "letters, digits, '.', '_', '-' (1..128 chars)",
                        name ) );
            }

            return name;
        }

        /**
         * @brief Checks if a string is a valid component identifier.
         *
         * Rules: start with A-Za-z, then allow A-Za-z0-9._- ; length 1..128.
         *
         * @param s String to check.
         * @return true if valid identifier, false otherwise.
         */
        static bool isIdentifier( const std::string& s ) noexcept
        {
            constexpr std::size_t kMinLen = 1;
            constexpr std::size_t kMaxLen = 128;

            if ( s.size() < kMinLen || s.size() > kMaxLen )
            {
                return false;
            }

            auto isAsciiAlpha = []( unsigned char c ) noexcept
                {
                    return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z');
                };

            auto isAsciiAlphaNum = []( unsigned char c ) noexcept
                {
                    return (c >= '0' && c <= '9') || (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z');
                };

            const unsigned char first = static_cast<unsigned char>(s[ 0 ]);

            if ( !isAsciiAlpha( first ) )
            {
                return false;
            }

            for ( unsigned char uc : s )
            {
                if ( isAsciiAlphaNum( uc ) )
                {
                    continue;
                }

                if ( uc == '.' || uc == '_' || uc == '-' )
                {
                    continue;
                }

                return false;
            }

            return true;
        }
    };
}
