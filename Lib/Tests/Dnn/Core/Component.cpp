/**
 * @file Component.cpp
 * @brief Base-contract tests for the Component<TDeviceType, TPrecision> template.
 *
 * Reference instance of the Mila base-contract test archetype (see
 * Specifications/Tests/Testing.md). Exercises the inherited lifecycle, the
 * execution-context state machine, the runtime/training-mode rules, name
 * validation, and the introspection surface ONCE, through a spy-capable harness
 * subclass. Concrete component tests (e.g. Gelu.Cuda.cpp) inherit this guarantee
 * and assert only their own delta.
 *
 * Device-agnostic base logic is tested on DeviceType::Cpu so it runs under the
 * MILA_ENABLE_CUDA=OFF CI gate. Tests that need a CUDA instantiation (e.g. the
 * device-type mismatch throw) live in the Component.Cuda.cpp companion.
 */

#include <gtest/gtest.h>
#include <chrono>
#include <filesystem>
#include <format>
#include <memory>
#include <stdexcept>
#include <string>
#include <sstream>
#include <system_error>
#include <vector>

import Mila;

namespace Mila::Tests::Dnn::Core
{
    using namespace Mila::Dnn;
    using namespace Mila::Dnn::Compute;
    using namespace Mila::Dnn::Serialization;

    namespace
    {
        // ================================================================
        // Spy-capable harness
        // ================================================================
        // A minimal Component subclass that implements the pure-virtual surface
        // trivially, records lifecycle-hook invocations, and surfaces the
        // protected members through expose* forwarders so negative paths can be
        // driven without a parent Network/CompositeComponent. Internal linkage
        // (anonymous namespace) keeps it from colliding with other test TUs.
        template<DeviceType TDeviceType, TensorDataType TPrecision = TensorDataType::FP32>
        class HarnessComponent : public Component<TDeviceType, TPrecision>
        {
        public:
            using Base = Component<TDeviceType, TPrecision>;

            explicit HarnessComponent( const std::string& name = "harness" )
                : Base( name )
            {}

            // -- Hook spies ---------------------------------------------
            int onBuilding_calls = 0;
            int onExecutionContextSet_calls = 0;
            int onTrainingModeChanging_calls = 0;
            TrainingMode last_training_mode{ TrainingMode::Normal };
            bool throw_on_execution_context_set = false;

            // -- Protected-surface forwarders (test only) ---------------
            void exposeSetExecutionContext( IExecutionContext* context )
            {
                this->setExecutionContext( context );
            }

            IExecutionContext* exposeGetExecutionContext() const
            {
                return this->getExecutionContext();
            }

            bool exposeHasExecutionContext() const noexcept
            {
                return this->hasExecutionContext();
            }

            // -- Pure-virtual implementations (trivial) -----------------
            void synchronize() override
            {
                this->getExecutionContext()->synchronize();
            }

            dim_t parameterCount() const override
            {
                return 0;
            }

            std::vector<ITensor*> getParameters() const override
            {
                return {};
            }

            std::vector<ITensor*> getGradients() const override
            {
                return {};
            }

            void save_( ModelArchive&, SerializationMode ) const override
            {}

            MemoryStats getMemoryStats() const override
            {
                return {};
            }

            const ComponentType getType() const override
            {
                return ComponentType::MockComponent;
            }

            DeviceId getDeviceId() const override
            {
                return this->getExecutionContext()->getDeviceId();
            }

            std::string toString() const override
            {
                std::ostringstream oss;
                oss << "HarnessComponent[" << this->getName()
                    << ", mode=" << static_cast<int>( this->getTrainingMode() ) << "]";

                return oss.str();
            }

        protected:
            void onExecutionContextSet() override
            {
                ++onExecutionContextSet_calls;

                if ( throw_on_execution_context_set )
                {
                    throw std::runtime_error( "harness: forced onExecutionContextSet failure" );
                }
            }

            void onBuilding( const BuildContext& ) override
            {
                ++onBuilding_calls;
            }

            void onTrainingModeChanging( TrainingMode mode ) override
            {
                ++onTrainingModeChanging_calls;
                last_training_mode = mode;
            }
        };

        using Harness = HarnessComponent<DeviceType::Cpu>;

        BuildContext cpuBuild( RuntimeMode mode, shape_t shape = shape_t{ 2, 3 } )
        {
            return BuildContext( std::move( shape ), mode );
        }

        // J. Static traits — compile-time contracts.
        static_assert( Harness::getDeviceType() == DeviceType::Cpu );
        static_assert( Harness::getPrecision() == TensorDataType::FP32 );
    }

    class ComponentTests : public ::testing::Test
    {
    protected:
        void SetUp() override
        {
            exec_context_ = createExecutionContext( Device::Cpu() );
        }

        // A harness already wired to the CPU context, ready to build().
        std::unique_ptr<Harness> contextualHarness( const std::string& name = "harness" )
        {
            auto component = std::make_unique<Harness>( name );
            component->exposeSetExecutionContext( exec_context_.get() );

            return component;
        }

        std::unique_ptr<IExecutionContext> exec_context_;
    };

    // ====================================================================
    // A. Construction & Name Validation
    // ====================================================================

    TEST_F( ComponentTests, Construct_AcceptsValidName )
    {
        Harness component( "valid_name-1.2" );

        EXPECT_EQ( component.getName(), "valid_name-1.2" );
    }

    TEST_F( ComponentTests, Construct_RejectsEmptyName )
    {
        EXPECT_THROW( Harness( "" ), std::invalid_argument );
    }

    TEST_F( ComponentTests, Construct_RejectsLeadingDigit )
    {
        EXPECT_THROW( Harness( "1abc" ), std::invalid_argument );
    }

    TEST_F( ComponentTests, Construct_RejectsLeadingNonAlpha )
    {
        EXPECT_THROW( Harness( "_abc" ), std::invalid_argument );
    }

    TEST_F( ComponentTests, Construct_RejectsIllegalCharacter )
    {
        EXPECT_THROW( Harness( "bad name" ), std::invalid_argument );
    }

    TEST_F( ComponentTests, Construct_RejectsOverlongName )
    {
        EXPECT_THROW( Harness( std::string( 129, 'a' ) ), std::invalid_argument );
    }

    TEST_F( ComponentTests, Construct_AcceptsMaxLengthName )
    {
        EXPECT_NO_THROW( Harness( std::string( 128, 'a' ) ) );
    }

    TEST_F( ComponentTests, Construct_AllowsDotUnderscoreHyphen )
    {
        EXPECT_NO_THROW( Harness( "a.b_c-d" ) );
    }

    // ====================================================================
    // B. Build Lifecycle
    // ====================================================================

    TEST_F( ComponentTests, Build_ThrowsWhenNoExecutionContext )
    {
        Harness component( "no_context" );

        EXPECT_THROW( component.build( cpuBuild( RuntimeMode::Training ) ), std::runtime_error );
    }

    TEST_F( ComponentTests, IsBuilt_FalseBeforeBuild )
    {
        auto component = contextualHarness();

        EXPECT_FALSE( component->isBuilt() );
    }

    TEST_F( ComponentTests, Build_SetsIsBuiltAndInvokesOnBuildingOnce )
    {
        auto component = contextualHarness();

        component->build( cpuBuild( RuntimeMode::Training ) );

        EXPECT_TRUE( component->isBuilt() );
        EXPECT_EQ( component->onBuilding_calls, 1 );
    }

    TEST_F( ComponentTests, Build_ThrowsWhenAlreadyBuilt )
    {
        auto component = contextualHarness();
        component->build( cpuBuild( RuntimeMode::Training ) );

        EXPECT_THROW( component->build( cpuBuild( RuntimeMode::Training ) ), std::runtime_error );
    }

    // ====================================================================
    // C. Execution Context state machine
    // ====================================================================

    TEST_F( ComponentTests, SetExecutionContext_ThrowsOnNull )
    {
        Harness component( "null_context" );

        EXPECT_THROW( component.exposeSetExecutionContext( nullptr ), std::invalid_argument );
    }

    TEST_F( ComponentTests, SetExecutionContext_InvokesHookOnce )
    {
        auto component = contextualHarness();

        EXPECT_EQ( component->onExecutionContextSet_calls, 1 );
        EXPECT_TRUE( component->exposeHasExecutionContext() );
    }

    TEST_F( ComponentTests, SetExecutionContext_ThrowsWhenAlreadySet )
    {
        auto component = contextualHarness();

        EXPECT_THROW( component->exposeSetExecutionContext( exec_context_.get() ), std::runtime_error );
    }

    TEST_F( ComponentTests, SetExecutionContext_RestoresNullOnHookThrow )
    {
        Harness component( "hook_throws" );
        component.throw_on_execution_context_set = true;

        EXPECT_THROW( component.exposeSetExecutionContext( exec_context_.get() ), std::runtime_error );
        EXPECT_FALSE( component.exposeHasExecutionContext() );
    }

    TEST_F( ComponentTests, GetExecutionContext_ThrowsWhenUnset )
    {
        Harness component( "unset" );

        EXPECT_THROW( component.exposeGetExecutionContext(), std::runtime_error );
    }

    TEST_F( ComponentTests, HasExecutionContext_TracksState )
    {
        Harness component( "tracks" );

        EXPECT_FALSE( component.exposeHasExecutionContext() );

        component.exposeSetExecutionContext( exec_context_.get() );

        EXPECT_TRUE( component.exposeHasExecutionContext() );
    }

    // ====================================================================
    // D. Runtime + Training Mode
    // ====================================================================

    TEST_F( ComponentTests, RuntimeMode_ReflectsTrainingBuild )
    {
        auto component = contextualHarness();
        component->build( cpuBuild( RuntimeMode::Training ) );

        EXPECT_EQ( component->getRuntimeMode(), RuntimeMode::Training );
        EXPECT_TRUE( component->isTrainingMode() );
        EXPECT_FALSE( component->isInferenceMode() );
    }

    TEST_F( ComponentTests, RuntimeMode_ReflectsInferenceBuild )
    {
        auto component = contextualHarness();
        component->build( cpuBuild( RuntimeMode::Inference ) );

        EXPECT_EQ( component->getRuntimeMode(), RuntimeMode::Inference );
        EXPECT_TRUE( component->isInferenceMode() );
        EXPECT_FALSE( component->isTrainingMode() );
    }

    TEST_F( ComponentTests, TrainingMode_DefaultsToNormalOnTrainingBuild )
    {
        auto component = contextualHarness();
        component->build( cpuBuild( RuntimeMode::Training ) );

        EXPECT_EQ( component->getTrainingMode(), TrainingMode::Normal );
    }

    TEST_F( ComponentTests, TrainingMode_ForcedEvalOnInferenceBuild )
    {
        auto component = contextualHarness();
        component->build( cpuBuild( RuntimeMode::Inference ) );

        EXPECT_EQ( component->getTrainingMode(), TrainingMode::Eval );
    }

    TEST_F( ComponentTests, SetTrainingMode_ThrowsBeforeBuild )
    {
        auto component = contextualHarness();

        EXPECT_THROW( component->setTrainingMode( TrainingMode::Eval ), std::runtime_error );
    }

    TEST_F( ComponentTests, SetTrainingMode_ThrowsOnInferenceBuilt )
    {
        auto component = contextualHarness();
        component->build( cpuBuild( RuntimeMode::Inference ) );

        EXPECT_THROW( component->setTrainingMode( TrainingMode::Eval ), std::runtime_error );
    }

    TEST_F( ComponentTests, SetTrainingMode_NormalToEvalInvokesHookOnce )
    {
        auto component = contextualHarness();
        component->build( cpuBuild( RuntimeMode::Training ) );

        component->setTrainingMode( TrainingMode::Eval );

        EXPECT_EQ( component->onTrainingModeChanging_calls, 1 );
        EXPECT_EQ( component->last_training_mode, TrainingMode::Eval );
        EXPECT_EQ( component->getTrainingMode(), TrainingMode::Eval );
    }

    TEST_F( ComponentTests, SetTrainingMode_SameModeIsNoOp )
    {
        auto component = contextualHarness();
        component->build( cpuBuild( RuntimeMode::Training ) );

        // Default is Normal; setting Normal again must not invoke the hook.
        component->setTrainingMode( TrainingMode::Normal );

        EXPECT_EQ( component->onTrainingModeChanging_calls, 0 );
    }

    TEST_F( ComponentTests, SetTrainingMode_EvalBackToNormal )
    {
        auto component = contextualHarness();
        component->build( cpuBuild( RuntimeMode::Training ) );

        component->setTrainingMode( TrainingMode::Eval );
        component->setTrainingMode( TrainingMode::Normal );

        EXPECT_EQ( component->onTrainingModeChanging_calls, 2 );
        EXPECT_EQ( component->getTrainingMode(), TrainingMode::Normal );
    }

    // ====================================================================
    // G. Parameters & Gradients (base defaults)
    // ====================================================================

    TEST_F( ComponentTests, Parameters_DefaultsAreEmpty )
    {
        auto component = contextualHarness();

        EXPECT_EQ( component->parameterCount(), 0 );
        EXPECT_TRUE( component->getParameters().empty() );
        EXPECT_TRUE( component->getGradients().empty() );
        EXPECT_TRUE( component->getParameterNames().empty() );
    }

    TEST_F( ComponentTests, ZeroGradients_DefaultIsNoOp )
    {
        auto component = contextualHarness();

        EXPECT_NO_THROW( component->zeroGradients() );
    }

    // NOTE: loadParameter() default-throw belongs here but requires an
    // ITensorBlob fixture; it is covered in the serialization-focused pass.

    // ====================================================================
    // I. Diagnostics
    // ====================================================================

    TEST_F( ComponentTests, ToString_NonEmpty )
    {
        auto component = contextualHarness( "diag" );

        EXPECT_FALSE( component->toString().empty() );
    }

    TEST_F( ComponentTests, StreamOperator_UsesToString )
    {
        auto component = contextualHarness( "diag" );

        std::ostringstream oss;
        oss << *component;

        EXPECT_EQ( oss.str(), component->toString() );
    }

    // ====================================================================
    // J. Static traits & type identity
    // ====================================================================

    TEST_F( ComponentTests, StaticTraits_DeviceTypeAndPrecision )
    {
        auto component = contextualHarness();

        EXPECT_EQ( component->getDeviceType(), DeviceType::Cpu );
        EXPECT_EQ( component->getPrecision(), TensorDataType::FP32 );
    }

    TEST_F( ComponentTests, GetType_ReturnsComponentType )
    {
        auto component = contextualHarness();

        EXPECT_EQ( component->getType(), ComponentType::MockComponent );
    }

    TEST_F( ComponentTests, GetDeviceId_ReturnsCpu )
    {
        auto component = contextualHarness();

        EXPECT_EQ( component->getDeviceId().type, DeviceType::Cpu );
    }

    // ====================================================================
    // K. Serialization base machinery
    // ====================================================================
    //
    // requireSerializableParameters() is the guard the save traversal calls before
    // each component, and saveParameterToArchive() is the per-tensor writer every
    // parameter-owning leaf delegates to. Both are exercised here once, on the
    // host-accessible memory path; the device-staging branch needs a device-only
    // dtype and lives in Component.Cuda.cpp.

    namespace
    {
        // A leaf carrying one real FP32 parameter. name_parameters == false reproduces
        // the shape the guard exists to reject: parameters owned, none named, so a
        // save_() that writes nothing is indistinguishable from a successful save.
        class ParameterComponent : public Component<DeviceType::Cpu, TensorDataType::FP32>
        {
        public:
            using Base = Component<DeviceType::Cpu, TensorDataType::FP32>;
            using TensorType = Tensor<TensorDataType::FP32, CpuMemoryResource>;

            ParameterComponent( const std::string& name, bool name_parameters )
                : Base( name ),
                weight_( std::make_shared<TensorType>( Device::Cpu(), shape_t{ 2, 3 } ) ),
                name_parameters_( name_parameters )
            {}

            void synchronize() override
            {}

            dim_t parameterCount() const override
            {
                return weight_->size();
            }

            std::vector<std::string> getParameterNames() const override
            {
                if ( name_parameters_ )
                {
                    return { "weight" };
                }

                return {};
            }

            std::vector<ITensor*> getParameters() const override
            {
                return { weight_.get() };
            }

            std::vector<ITensor*> getGradients() const override
            {
                return {};
            }

            void save_( ModelArchive& archive, SerializationMode ) const override
            {
                this->saveParameterToArchive( archive, "weight", *weight_ );
            }

            void saveFlatTensors( Serialization::SafeTensorsWriter& writer, const std::string& prefix,
                Serialization::TensorSavePass pass ) const override
            {
                this->saveParameterToWriter( writer, prefix + ".weight", *weight_, pass );
            }

            /// Make the parameter part of @p parent, from @p offset.
            void holdViewOf( const TensorType& parent, dim_t offset )
            {
                weight_ = std::make_shared<TensorType>( parent.view( weight_->shape(), offset ) );
            }

            MemoryStats getMemoryStats() const override
            {
                return {};
            }

            const ComponentType getType() const override
            {
                return ComponentType::MockComponent;
            }

            DeviceId getDeviceId() const override
            {
                return Device::Cpu();
            }

            std::string toString() const override
            {
                return std::string( "ParameterComponent:" ) + this->getName();
            }

        private:
            std::shared_ptr<TensorType> weight_;
            bool name_parameters_;
        };

        std::filesystem::path makeTempArchivePath( const std::string& tag )
        {
            const auto stamp = std::chrono::high_resolution_clock::now().time_since_epoch().count();

            return std::filesystem::temp_directory_path()
                / std::format( "mila_test_component_{}_{}.mila", tag, stamp );
        }
    }

    TEST( ComponentSerializationTests, RequireSerializableParameters_ThrowsWhenParametersAreUnnamed )
    {
        ParameterComponent component( "unnamed", false );

        ASSERT_GT( component.parameterCount(), 0 );
        EXPECT_THROW( component.requireSerializableParameters(), std::runtime_error );
    }

    TEST( ComponentSerializationTests, RequireSerializableParameters_PassesWhenParametersAreNamed )
    {
        ParameterComponent component( "named", true );

        EXPECT_NO_THROW( component.requireSerializableParameters() );
    }

    TEST( ComponentSerializationTests, RequireSerializableParameters_PassesWhenParameterless )
    {
        // The six stateless components with an empty save_() rely on this: no
        // parameters means no names are required and the guard must stay silent.
        HarnessComponent<DeviceType::Cpu> component( "stateless" );

        ASSERT_EQ( component.parameterCount(), 0 );
        EXPECT_NO_THROW( component.requireSerializableParameters() );
    }

    TEST( ComponentSerializationTests, SaveParameterToArchive_RecordsDtypeShapeAndByteCount )
    {
        const auto path = makeTempArchivePath( "param" );
        std::error_code ec;
        std::filesystem::remove( path, ec );

        ParameterComponent component( "named", true );

        {
            ModelArchive archive( path.string(), std::make_unique<ZipSerializer>(), OpenMode::Write );
            component.save_( archive, SerializationMode::Checkpoint );
        }

        ModelArchive reader( path.string(), std::make_unique<ZipSerializer>(), OpenMode::Read );

        ASSERT_TRUE( reader.hasFile( "tensors/weight/meta.json" ) );
        ASSERT_TRUE( reader.hasFile( "tensors/weight/data.bin" ) );

        const SerializationMetadata meta = reader.readMetadata( "tensors/weight/meta.json" );

        EXPECT_EQ( meta.getString( "dtype" ), "FP32" );
        EXPECT_EQ( meta.getShape( "shape" ), ( shape_t{ 2, 3 } ) );

        // 6 elements at 4 bytes. The recorded count and the blob on disk must agree --
        // they did not before, when the byte count came from one dtype and the buffer
        // from another.
        EXPECT_EQ( meta.getInt( "total_bytes" ), 24 );
        EXPECT_EQ( reader.getFileSize( "tensors/weight/data.bin" ), 24u );

        std::filesystem::remove( path, ec );
    }

    // A parameter can be part of a larger tensor, as a weight a program installs may be.
    TEST( ComponentSerializationTests, AParameterThatIsAViewIsSavedAsTheViewAlone )
    {
        using TensorType = ParameterComponent::TensorType;

        TensorType parent( Device::Cpu(), shape_t{ 12 } );

        for ( int index = 0; index < 12; ++index )
        {
            parent.data()[ index ] = static_cast<float>( index );
        }

        ParameterComponent component( "view", true );
        component.holdViewOf( parent, 4 );

        const auto path = makeTempArchivePath( "view" );
        const auto flat_path = makeTempArchivePath( "view_flat" );

        {
            ModelArchive archive( path.string(), std::make_unique<ZipSerializer>(), OpenMode::Write );
            component.save_( archive, SerializationMode::Checkpoint );
        }

        {
            Serialization::SafeTensorsWriter writer( flat_path );
            component.saveFlatTensors( writer, "leaf", Serialization::TensorSavePass::Declare );
            writer.beginData();
            component.saveFlatTensors( writer, "leaf", Serialization::TensorSavePass::Write );
            writer.close();
        }

        const std::vector<float> expected = { 4.0f, 5.0f, 6.0f, 7.0f, 8.0f, 9.0f };
        const std::size_t expected_bytes = expected.size() * sizeof( float );

        {
            ModelArchive reader( path.string(), std::make_unique<ZipSerializer>(), OpenMode::Read );

            ASSERT_EQ( reader.getFileSize( "tensors/weight/data.bin" ), expected_bytes );
            EXPECT_EQ( reader.readMetadata( "tensors/weight/meta.json" ).getInt( "total_bytes" ),
                static_cast<std::int64_t>( expected_bytes ) );

            std::vector<float> saved( expected.size() );
            reader.readBlobInto( "tensors/weight/data.bin", saved.data(), expected_bytes );
            EXPECT_EQ( saved, expected );
        }

        {
            Serialization::WeightsReader reader( flat_path );
            const auto blob = reader.readTensorBlob<CpuMemoryResource>( "leaf.weight" );

            ASSERT_EQ( blob.sizeBytes(), expected_bytes );
            const auto* saved = static_cast<const float*>( blob.data() );
            EXPECT_EQ( std::vector<float>( saved, saved + expected.size() ), expected );
        }

        std::error_code ec;
        std::filesystem::remove( path, ec );
        std::filesystem::remove( flat_path, ec );
    }
}
