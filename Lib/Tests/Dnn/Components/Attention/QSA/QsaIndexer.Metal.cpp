/**
 * @file QsaIndexer.Metal.cpp
 * @brief QsaIndexer on Metal: its selection against an exact one, Qwen 4's tiny reference, and the state it carries.
 *
 * The reference is the CUDA gate's (QsaIndexer.Cuda.cpp), and the tests that need it skip when it is absent.
 */

#include <gtest/gtest.h>

import Mila;
import std;
import Serialization.Tensor;

#include "../../MetalReference.h"
#include "../../Embeddings/NgramTable.Metal.h"

namespace Mila::Tests::Dnn::Components::Attention
{
    using namespace Mila::Dnn;
    using namespace Mila::Dnn::Compute;
    using namespace Mila::Tests::Dnn::MetalReference;
    using namespace Mila::Tests::Dnn::NgramTableMetal;

    namespace
    {
        namespace fs = std::filesystem;

        // The tiny reference: hidden 256, 4 indexer heads of 64 under the attention's 32 rotated channels at theta 1e7, budget 8,
        // compress ratio 4, 64 positions; its one full-attention layer is index 3.
        constexpr dim_t kModelDim = 256;
        constexpr dim_t kRatio = 4;
        constexpr dim_t kBudget = 8;
        constexpr float kTheta = 1.0e7f;

        QsaIndexerConfig captureConfig()
        {
            return QsaIndexerConfig( kModelDim, 4, 64, kBudget, kRatio, 64 ).withRotation( 32, kTheta ).withEpsilon( 1e-6f );
        }

        std::vector<int> idsOf( const DeviceInt32& tensor )
        {
            const auto host = toHost<TensorDataType::INT32>( tensor );

            return std::vector<int>( host.data(), host.data() + host.size() );
        }

        /// The tokens a selection row names, checking it lists them ascending, once each, then only -1.
        std::set<int> selectedTokens( std::span<const int> row )
        {
            const auto end = std::ranges::find( row, -1 );

            EXPECT_TRUE( std::ranges::is_sorted( row.begin(), end, std::ranges::less_equal{} ) || end - row.begin() < 2
                || std::adjacent_find( row.begin(), end, std::greater_equal<>{} ) == end );
            EXPECT_EQ( std::count( end, row.end(), -1 ), row.end() - end );

            return std::set<int>( row.begin(), end );
        }

        template<typename TPrecisionConstant>
        class QsaIndexerMetalOp : public ::testing::Test
        {
        };

        TYPED_TEST_SUITE( QsaIndexerMetalOp, Precisions, PrecisionNames );

        template<typename TPrecisionConstant>
        class QsaIndexerMetal : public ::testing::Test
        {
        protected:
            static constexpr TensorDataType P = TPrecisionConstant::value;

            using IndexerType = QsaIndexer<DeviceType::Metal, P>;
            using DeviceTensor = Tensor<P, MetalMemoryResource>;

            static std::unique_ptr<IndexerType> built( const QsaIndexerConfig& config, dim_t tokens, std::span<const float> projection,
                std::span<const float> query_norm, std::span<const float> key_norm, dim_t decode_tokens = 1 )
            {
                auto indexer = std::make_unique<IndexerType>( "indexer", config, Device::Metal( 0 ) );
                indexer->build( BuildContext( shape_t{ 1, config.getMaxSequenceLength(), kModelDim }, RuntimeMode::Inference, false )
                    .withPrefillSize( tokens ).withDecodeTokens( decode_tokens ) );
                indexer->synchronize();

                const std::pair<const char*, std::span<const float>> weights[] = {
                    { "indexer.fc_qk_proj", projection }, { "indexer.q_norm", query_norm }, { "indexer.k_norm", key_norm } };

                for ( const auto& [ child, values ] : weights )
                {
                    auto& parameter = *static_cast<DeviceTensor*>( indexer->findComponent( child )->getParameters().at( 0 ) );

                    EXPECT_EQ( parameter.size(), static_cast<dim_t>( values.size() ) ) << child;
                    fill( parameter, values );
                }

                return indexer;
            }

            static std::vector<int> prefill( IndexerType& indexer, std::span<const float> input, dim_t position )
            {
                const auto tensor = inputTensor( input );
                const auto& selected = indexer.prefill( tensor, position );
                indexer.synchronize();

                return idsOf( selected );
            }

            static std::vector<int> decode( IndexerType& indexer, std::span<const float> input, dim_t position )
            {
                const auto tensor = inputTensor( input );
                indexer.getExecutionContext()->setDecodePosition( position );
                const auto& selected = indexer.decode( tensor, position );
                indexer.synchronize();

                return idsOf( selected );
            }

            static DeviceTensor inputTensor( std::span<const float> input )
            {
                return metalTensor<P>( input, shape_t{ 1, static_cast<dim_t>( input.size() ) / kModelDim, kModelDim } );
            }

            static std::vector<std::byte> stateOf( IndexerType& indexer, dim_t length )
            {
                std::vector<std::byte> state( indexer.stateBytes( length ) );
                indexer.copyStateOut( length, state );
                indexer.synchronize();

                return state;
            }
        };

        TYPED_TEST_SUITE( QsaIndexerMetal, Precisions, PrecisionNames );

        template<typename TPrecisionConstant>
        class QsaIndexerMetalReference : public QsaIndexerMetal<TPrecisionConstant>
        {
        protected:
            using IndexerType = typename QsaIndexerMetal<TPrecisionConstant>::IndexerType;

            void SetUp() override
            {
                if ( !fs::exists( capturePath() ) || !fs::exists( captureDirectory() / "weights_fp32.safetensors" ) )
                {
                    GTEST_SKIP() << "Qwen 4 tiny reference not present at: " << captureDirectory().string();
                }

                capture_ = std::make_unique<Serialization::WeightsReader>( capturePath() );
                weights_ = std::make_unique<Serialization::WeightsReader>( captureDirectory() / "weights_fp32.safetensors" );
            }

            /// The capture's weights; with @p zero_projection every query and key is zero, so every block scores the same.
            std::unique_ptr<IndexerType> loaded( bool zero_projection = false, dim_t decode_tokens = 1 )
            {
                const std::string source = "model.layers.3.self_attn.indexer.";
                auto projection = valuesOf<float>( *weights_, source + "index_qk_proj.weight" );

                if ( zero_projection )
                {
                    std::ranges::fill( projection, 0.0f );
                }

                return this->built( captureConfig(), kWidestStep, projection, valuesOf<float>( *weights_, source + "q_layernorm.weight" ),
                    valuesOf<float>( *weights_, source + "k_layernorm.weight" ), decode_tokens );
            }

            /// The attention input of @p count capture steps, one after another.
            std::vector<float> inputOf( std::size_t first_step, std::size_t count = 1 )
            {
                const auto steps = captureSteps();
                std::vector<float> input;

                for ( std::size_t i = first_step; i < first_step + count; ++i )
                {
                    const auto one = valuesOf<float>( *capture_, steps[i].name + ".layer3.attn_residual.mixed" );
                    input.insert( input.end(), one.begin(), one.end() );
                }

                return input;
            }

            std::vector<int> runStep( IndexerType& indexer, std::size_t i )
            {
                const Step step = captureSteps()[i];

                return step.length > 1 ? this->prefill( indexer, inputOf( i ), step.first ) : this->decode( indexer, inputOf( i ), step.first );
            }

            /// The capture's selection for each query of a step.
            std::vector<std::set<int>> capturedSelection( const Step& step )
            {
                const auto mask = valuesOf<std::int32_t>( *capture_, step.name + ".layer3.indexer.selected" );
                const std::size_t keys = mask.size() / static_cast<std::size_t>( step.length );
                std::vector<std::set<int>> rows( static_cast<std::size_t>( step.length ) );

                for ( std::size_t i = 0; i < mask.size(); ++i )
                {
                    if ( mask[i] != 0 )
                    {
                        rows[i / keys].insert( static_cast<int>( i % keys ) );
                    }
                }

                return rows;
            }

            std::unique_ptr<Serialization::WeightsReader> capture_;
            std::unique_ptr<Serialization::WeightsReader> weights_;
        };

        TYPED_TEST_SUITE( QsaIndexerMetalReference, Precisions, PrecisionNames );

        std::span<const int> rowOf( const std::vector<int>& selected, dim_t row, dim_t width )
        {
            return std::span( selected ).subspan( static_cast<std::size_t>( row * width ), static_cast<std::size_t>( width ) );
        }
    }

    // Small whole numbers score exactly and tie often, so the selection is known to the last token: the best blocks, the lowest among
    // equals, then the tail. Two sequences, scored in one pass and in runs of three queries, from a first block to thousands.
    TYPED_TEST( QsaIndexerMetalOp, SelectionIsTheTopBlocksLowestFirstAndTheTail )
    {
        constexpr TensorDataType kPrecision = TypeParam::value;
        constexpr dim_t kSequences = 2;
        constexpr dim_t kHeads = 3;
        constexpr dim_t kHeadDim = 16;
        constexpr dim_t kTokens = 37;
        constexpr dim_t kMaxSequence = 12000;

        const auto config = QsaIndexerConfig( kModelDim, kHeads, kHeadDim, 160, kRatio, kMaxSequence ).withRotation( 8, kTheta );
        const dim_t blocks = config.getMaxBlocks();
        const dim_t width = config.getSelectionWidth();

        auto context = createExecutionContext( Device::Metal( 0 ) );
        const typename OperationTraits<OperationType::QsaIndexerOp, DeviceType::Metal, kPrecision>::type operation( context.get(), config );

        std::mt19937 engine( 11 );
        std::uniform_int_distribution<int> whole( -2, 2 );

        const auto wholeNumbers = [&]( dim_t count )
        {
            std::vector<float> values( static_cast<std::size_t>( count ) );
            std::ranges::generate( values, [&] { return static_cast<float>( whole( engine ) ); } );

            return values;
        };

        const auto query = wholeNumbers( kSequences * kTokens * kHeads * kHeadDim );
        const auto cache = wholeNumbers( kSequences * blocks * kHeadDim );
        const auto device_query = metalTensor<kPrecision>( query, shape_t{ kSequences, kTokens, kHeads * kHeadDim } );
        const auto device_cache = metalTensor<kPrecision>( cache, shape_t{ kSequences, blocks, kHeadDim } );

        for ( const dim_t position : { 0, 158, 163, 171, 220, 223, 225, 1000, 5001, 11963 } )
        {
            for ( const dim_t rows : { kTokens, dim_t{ 20 }, dim_t{ 3 } } )
            {
                for ( const bool is_decode : { false, true } )
                {
                    Tensor<TensorDataType::FP32, MetalMemoryResource> scores( Device::Metal( 0 ), shape_t{ kSequences * rows * blocks } );
                    DeviceInt32 selected( Device::Metal( 0 ), shape_t{ kSequences, kTokens, width } );

                    context->setDecodePosition( is_decode ? position : 0 );
                    operation.select( selected, device_query, device_cache, scores, kSequences, kTokens, position, is_decode );
                    context->synchronize();

                    const auto actual = idsOf( selected );

                    for ( dim_t row = 0; row < kSequences * kTokens; ++row )
                    {
                        const dim_t sequence = row / kTokens;
                        const dim_t at = position + row % kTokens;
                        const dim_t visible = ( at + 1 ) / kRatio;

                        std::vector<std::pair<int, dim_t>> ranked;

                        for ( dim_t b = 0; b < visible; ++b )
                        {
                            int score = 0;

                            for ( dim_t h = 0; h < kHeads; ++h )
                            {
                                int product = 0;

                                for ( dim_t c = 0; c < kHeadDim; ++c )
                                {
                                    product += static_cast<int>( query[static_cast<std::size_t>( ( row * kHeads + h ) * kHeadDim + c )] )
                                        * static_cast<int>( cache[static_cast<std::size_t>( ( sequence * blocks + b ) * kHeadDim + c )] );
                                }

                                score += std::max( product, 0 );
                            }

                            ranked.emplace_back( -score, b );
                        }

                        std::ranges::sort( ranked );
                        ranked.resize( static_cast<std::size_t>( std::min( visible, config.getBlockBudget() ) ) );

                        std::vector<int> expected;

                        for ( const auto& [ score, b ] : ranked )
                        {
                            for ( dim_t i = 0; i < kRatio; ++i )
                            {
                                expected.push_back( static_cast<int>( b * kRatio + i ) );
                            }
                        }

                        std::ranges::sort( expected );

                        for ( dim_t token = visible * kRatio; token <= at; ++token )
                        {
                            expected.push_back( static_cast<int>( token ) );
                        }

                        expected.resize( static_cast<std::size_t>( width ), -1 );

                        ASSERT_TRUE( std::ranges::equal( rowOf( actual, row, width ), expected ) )
                            << "position " << at << ", sequence " << sequence << ", " << rows << " queries a pass" << ( is_decode ? ", decode" : "" );
                    }
                }
            }
        }
    }

    // Channels rotate in pairs half the rotated width apart, at the far end of a long context too, and the rest of a head stays.
    TYPED_TEST( QsaIndexerMetalOp, QueriesRotateAtTheirPositions )
    {
        constexpr TensorDataType kPrecision = TypeParam::value;
        constexpr dim_t kTokens = 3;
        constexpr dim_t kHeads = 2;
        constexpr dim_t kHeadDim = 48;
        constexpr dim_t kRotaryDim = 32;

        const auto config = QsaIndexerConfig( kModelDim, kHeads, kHeadDim, kBudget, kRatio, 262144 ).withRotation( kRotaryDim, kTheta );
        auto context = createExecutionContext( Device::Metal( 0 ) );
        const typename OperationTraits<OperationType::QsaIndexerOp, DeviceType::Metal, kPrecision>::type operation( context.get(), config );
        const auto values = randomValues( static_cast<std::size_t>( kTokens * kHeads * kHeadDim ), 3, 1.0f );

        for ( const dim_t position : { 0, 1000, 262141 } )
        {
            for ( const bool is_decode : { false, true } )
            {
                auto query = metalTensor<kPrecision>( values, shape_t{ 1, kTokens, kHeads * kHeadDim } );

                context->setDecodePosition( is_decode ? position : 0 );
                operation.rotateQueries( query, 1, kTokens, position, is_decode );
                context->synchronize();

                const auto stored = asStored<kPrecision>( std::span<const float>( values ) );
                std::vector<double> expected = stored;

                for ( std::size_t i = 0; i < stored.size(); ++i )
                {
                    const dim_t channel = static_cast<dim_t>( i ) % kHeadDim;
                    const dim_t pair = channel % ( kRotaryDim / 2 );

                    if ( channel < kRotaryDim )
                    {
                        // The frequency in 32 bits, as every implementation of the rotation has it.
                        const float frequency = std::pow( kTheta, -2.0f * static_cast<float>( pair ) / static_cast<float>( kRotaryDim ) );
                        const double angle = static_cast<double>( position + static_cast<dim_t>( i ) / ( kHeads * kHeadDim ) ) * frequency;

                        expected[i] = channel < kRotaryDim / 2
                            ? stored[i] * std::cos( angle ) - stored[i + kRotaryDim / 2] * std::sin( angle )
                            : stored[i] * std::cos( angle ) + stored[i - kRotaryDim / 2] * std::sin( angle );
                    }
                }

                const double error = relativeError( readFloats<kPrecision>( query ), expected );

                std::cout << std::format( "[ QSA rotation Metal ] position {}: {:.2e}\n", position, error );
                EXPECT_LE( error, position > 100000 ? 2e-2 : kBar<kPrecision> ) << position;
            }
        }
    }

    // Two sequences' raw keys taken in calls of 6, 1, 1, 5 and 3 tokens: each block's key is the mean of its tokens' keys, normed and
    // rotated at its first position, whichever calls its tokens came in, and the open block holds the raw keys of the tokens past it.
    TYPED_TEST( QsaIndexerMetalOp, ABlocksKeyIsTheRotatedNormOfItsTokensMean )
    {
        constexpr TensorDataType kPrecision = TypeParam::value;
        constexpr dim_t kSequences = 2;
        constexpr dim_t kHeadDim = 48;
        constexpr dim_t kRotaryDim = 32;
        constexpr dim_t kTokens = 16;
        constexpr double kEpsilon = 0.25;

        const auto config = QsaIndexerConfig( kModelDim, 1, kHeadDim, kBudget, kRatio, 24 ).withRotation( kRotaryDim, kTheta )
            .withEpsilon( static_cast<float>( kEpsilon ) );
        auto context = createExecutionContext( Device::Metal( 0 ) );
        const typename OperationTraits<OperationType::QsaIndexerOp, DeviceType::Metal, kPrecision>::type operation( context.get(), config );

        const auto keys = randomValues( static_cast<std::size_t>( kSequences * kTokens * kHeadDim ), 21, 1.0f );
        const auto weight = randomValues( static_cast<std::size_t>( kHeadDim ), 22, 0.3f );
        const auto device_weight = metalTensor<kPrecision>( weight, shape_t{ kHeadDim } );
        const std::vector<float> zeros( static_cast<std::size_t>( kSequences * config.getMaxBlocks() * kHeadDim ), 0.0f );

        auto cache = metalTensor<kPrecision>( zeros, shape_t{ kSequences, config.getMaxBlocks(), kHeadDim } );
        auto open_block = metalTensor<kPrecision>( std::span( zeros ).first( static_cast<std::size_t>( kSequences * kRatio * kHeadDim ) ),
            shape_t{ kSequences, kRatio, kHeadDim } );

        const auto keyAt = [&]( dim_t sequence, dim_t token, dim_t channel )
        {
            return asStored<kPrecision>( keys[static_cast<std::size_t>( ( sequence * kTokens + token ) * kHeadDim + channel )] );
        };

        dim_t position = 0;

        for ( const dim_t tokens : { 6, 1, 1, 5, 3 } )
        {
            std::vector<float> taken;

            for ( dim_t s = 0; s < kSequences; ++s )
            {
                const auto start = keys.begin() + static_cast<std::ptrdiff_t>( ( s * kTokens + position ) * kHeadDim );
                taken.insert( taken.end(), start, start + static_cast<std::ptrdiff_t>( tokens * kHeadDim ) );
            }

            const auto device_keys = metalTensor<kPrecision>( taken, shape_t{ kSequences, tokens, kHeadDim } );
            const bool is_decode = tokens == 1;

            context->setDecodePosition( is_decode ? position : 0 );
            operation.compress( cache, open_block, device_keys, device_weight, kSequences, tokens, position, is_decode );
            context->synchronize();
            position += tokens;

            const auto open_rows = readFloats<kPrecision>( open_block );

            for ( dim_t s = 0; s < kSequences; ++s )
            {
                for ( dim_t token = position / kRatio * kRatio; token < position; ++token )
                {
                    for ( dim_t c = 0; c < kHeadDim; ++c )
                    {
                        ASSERT_EQ( open_rows[static_cast<std::size_t>( ( s * kRatio + token % kRatio ) * kHeadDim + c )], keyAt( s, token, c ) )
                            << "sequence " << s << ", token " << token << " after " << position;
                    }
                }
            }
        }

        std::vector<double> expected( zeros.size(), 0.0 );

        for ( dim_t s = 0; s < kSequences; ++s )
        {
            for ( dim_t block = 0; block < kTokens / kRatio; ++block )
            {
                std::vector<double> mean( static_cast<std::size_t>( kHeadDim ) );
                double squares = 0.0;

                for ( dim_t c = 0; c < kHeadDim; ++c )
                {
                    double sum = 0.0;

                    for ( dim_t i = 0; i < kRatio; ++i )
                    {
                        sum += keyAt( s, block * kRatio + i, c );
                    }

                    mean[static_cast<std::size_t>( c )] = sum / kRatio;
                    squares += sum / kRatio * sum / kRatio;
                }

                for ( dim_t c = 0; c < kHeadDim; ++c )
                {
                    const auto normed = [&]( dim_t channel )
                    {
                        return mean[static_cast<std::size_t>( channel )] / std::sqrt( squares / kHeadDim + kEpsilon )
                            * ( 1.0 + asStored<kPrecision>( weight[static_cast<std::size_t>( channel )] ) );
                    };

                    const dim_t pairs = kRotaryDim / 2;
                    const double angle = static_cast<double>( block * kRatio ) * std::pow( static_cast<double>( kTheta ), -2.0 * static_cast<double>( c % pairs ) / kRotaryDim );

                    expected[static_cast<std::size_t>( ( s * config.getMaxBlocks() + block ) * kHeadDim + c )] =
                        c >= kRotaryDim ? normed( c )
                        : c < pairs ? normed( c ) * std::cos( angle ) - normed( c + pairs ) * std::sin( angle )
                        : normed( c ) * std::cos( angle ) + normed( c - pairs ) * std::sin( angle );
                }
            }
        }

        EXPECT_LE( relativeError( readFloats<kPrecision>( cache ), expected ), kBar<kPrecision> );
    }

    // Every query of both prefill chunks and every decode step selects exactly the reference's tokens: its tail and the blocks whose
    // compressed keys score highest, the compressed keys carried across the chunk boundary and every step.
    TYPED_TEST( QsaIndexerMetalReference, EveryQuerySelectsTheCapturesTokens )
    {
        auto indexer = this->loaded();
        const auto steps = captureSteps();
        const dim_t width = captureConfig().getSelectionWidth();
        int binding = 0;

        for ( std::size_t i = 0; i < steps.size(); ++i )
        {
            const auto actual = this->runStep( *indexer, i );
            const auto expected = this->capturedSelection( steps[i] );

            for ( dim_t t = 0; t < steps[i].length; ++t )
            {
                EXPECT_EQ( selectedTokens( rowOf( actual, t, width ) ), expected[static_cast<std::size_t>( t )] ) << steps[i].name << " query " << t;
                binding += ( steps[i].first + t + 1 ) / kRatio > kBudget / kRatio ? 1 : 0;
            }
        }

        EXPECT_GT( binding, 0 );
        std::cout << std::format( "[ QsaIndexer Metal gate ] {} queries past the budget\n", binding );
    }

    // The capture's decode steps, several in one call: every query still selects the reference's tokens, a block that completes inside
    // the call included, whatever the runs the eight steps are cut into.
    TYPED_TEST( QsaIndexerMetalReference, ADecodeOfSeveralTokensSelectsTheCapturesTokens )
    {
        const auto steps = captureSteps();
        const dim_t width = captureConfig().getSelectionWidth();

        for ( const std::vector<std::size_t>& runs : { std::vector<std::size_t>{ 8 }, { 3, 5 }, { 1, 2, 4, 1 }, { 6, 2 } } )
        {
            auto indexer = this->loaded();

            for ( std::size_t i = 0; i < 2; ++i )
            {
                ( void )this->runStep( *indexer, i );
            }

            std::size_t next = 2;

            for ( const std::size_t tokens : runs )
            {
                const auto actual = this->decode( *indexer, this->inputOf( next, tokens ), steps[next].first );

                for ( std::size_t t = 0; t < tokens; ++t )
                {
                    EXPECT_EQ( selectedTokens( rowOf( actual, static_cast<dim_t>( t ), width ) ), this->capturedSelection( steps[next + t] ).front() )
                        << steps[next + t].name << ", " << tokens << " tokens in the call";
                }

                next += tokens;
            }
        }
    }

    // Eight tokens that may be rejected select what a decode of them selects and leave the open block as it was, and after the first of
    // them are taken in the state is, byte for byte, the one a decode of those alone leaves.
    TYPED_TEST( QsaIndexerMetalReference, DecodeTokensTakesInOnlyTheTokensThatStay )
    {
        constexpr dim_t kTokens = 8;
        const dim_t position = captureSteps()[2].first;
        const auto input = this->inputOf( 2, static_cast<std::size_t>( kTokens ) );

        for ( dim_t accepted = 0; accepted <= kTokens; ++accepted )
        {
            auto undecided = this->loaded( false, kTokens );
            auto expected = this->loaded();

            for ( std::size_t i = 0; i < 2; ++i )
            {
                ( void )this->runStep( *undecided, i );
                ( void )this->runStep( *expected, i );
            }

            const auto before = this->stateOf( *undecided, position );
            const auto tensor = this->inputTensor( input );

            undecided->getExecutionContext()->setDecodePosition( position );
            const auto& selected = undecided->decodeTokens( tensor, position );
            undecided->synchronize();

            const auto together = idsOf( selected );
            EXPECT_EQ( this->stateOf( *undecided, position ), before );

            if ( accepted > 0 )
            {
                undecided->advanceState( accepted, position );

                const auto alone = this->decode( *expected, std::span( input ).first( static_cast<std::size_t>( accepted * kModelDim ) ), position );
                EXPECT_TRUE( std::ranges::equal( alone, std::span( together ).first( alone.size() ) ) ) << accepted;
            }

            EXPECT_EQ( this->stateOf( *undecided, position + accepted ), this->stateOf( *expected, position + accepted ) ) << accepted;
        }

        EXPECT_THROW( this->loaded()->advanceState( 1, position ), std::invalid_argument );
    }

    // A saved state put into a new indexer, and an open block put back after a later write, each go on as the sequence would have.
    TYPED_TEST( QsaIndexerMetalReference, AReturnToASavedStateGoesOnAsTheSequenceDid )
    {
        const auto steps = captureSteps();
        auto indexer = this->loaded();
        auto restored = this->loaded();

        for ( std::size_t i = 0; i < 4; ++i )
        {
            ( void )this->runStep( *indexer, i );
        }

        const auto state = this->stateOf( *indexer, steps[4].first );
        restored->copyStateIn( steps[4].first, state );

        auto snapshot = indexer->makeOpenBlockSnapshot();
        indexer->snapshotOpenBlock( snapshot );
        indexer->synchronize();

        std::vector<std::vector<int>> first_time;

        for ( std::size_t i = 4; i < steps.size(); ++i )
        {
            first_time.push_back( this->runStep( *indexer, i ) );
        }

        indexer->restoreOpenBlock( snapshot );

        for ( std::size_t i = 4; i < steps.size(); ++i )
        {
            EXPECT_EQ( this->runStep( *indexer, i ), first_time[i - 4] ) << steps[i].name;
            EXPECT_EQ( this->runStep( *restored, i ), first_time[i - 4] ) << steps[i].name;
        }

        EXPECT_THROW( restored->copyStateIn( steps[4].first + 1, state ), std::invalid_argument );
    }

    TYPED_TEST( QsaIndexerMetalReference, EqualScoresKeepTheLowestBlocksAndTheTail )
    {
        auto indexer = this->loaded( true );
        const auto steps = captureSteps();
        const dim_t width = captureConfig().getSelectionWidth();

        for ( std::size_t i = 0; i < steps.size(); ++i )
        {
            const auto actual = this->runStep( *indexer, i );

            for ( dim_t t = 0; t < steps[i].length; ++t )
            {
                const dim_t at = steps[i].first + t;
                const dim_t visible = ( at + 1 ) / kRatio;
                std::set<int> expected;

                for ( dim_t token = 0; token <= at; ++token )
                {
                    if ( visible <= kBudget / kRatio || token < kBudget || token >= visible * kRatio )
                    {
                        expected.insert( static_cast<int>( token ) );
                    }
                }

                EXPECT_EQ( selectedTokens( rowOf( actual, t, width ) ), expected ) << steps[i].name << " query " << t;
            }
        }
    }

    // At the 35B-A3B's own indexer (4 heads of 128, a budget of 2,048 in blocks of 4) a prefill and a decode choose the same keys. Random
    // keys score close together, so rounding moves a few at the budget's edge.
    TYPED_TEST( QsaIndexerMetal, PublishedGeometryALongPrefillSelectsAsDecodeDoes )
    {
        constexpr dim_t kBefore = 4099;
        constexpr dim_t kCompared = 37;
        constexpr dim_t kChunk = 2048;

        const auto config = QsaIndexerConfig( kModelDim, 4, 128, 2048, kRatio, 8192 ).withRotation( 32, kTheta ).withEpsilon( 1e-6f );
        const dim_t width = config.getSelectionWidth();
        const auto projection = randomValues( static_cast<std::size_t>( 5 * 128 * kModelDim ), 7, 0.06f );
        const auto input = randomValues( static_cast<std::size_t>( ( kBefore + kCompared ) * kModelDim ), 8, 1.0f );
        const std::vector<float> norm( 128, 0.0f );

        auto prefilled = this->built( config, kChunk, projection, norm, norm );
        auto decoded = this->built( config, kChunk, projection, norm, norm );

        const auto rows = [&]( dim_t first, dim_t length )
        {
            return std::span<const float>( input ).subspan( static_cast<std::size_t>( first * kModelDim ), static_cast<std::size_t>( length * kModelDim ) );
        };

        for ( dim_t at = 0; at < kBefore; at += kChunk )
        {
            ( void )this->prefill( *prefilled, rows( at, std::min( kChunk, kBefore - at ) ), at );
            ( void )this->prefill( *decoded, rows( at, std::min( kChunk, kBefore - at ) ), at );
        }

        const auto together = this->prefill( *prefilled, rows( kBefore, kCompared ), kBefore );
        dim_t fewest_shared = width;

        for ( dim_t t = 0; t < kCompared; ++t )
        {
            const auto mine = selectedTokens( rowOf( together, t, width ) );
            const auto alone = selectedTokens( this->decode( *decoded, rows( kBefore + t, 1 ), kBefore + t ) );

            ASSERT_EQ( mine.size(), alone.size() );
            ASSERT_GE( static_cast<dim_t>( mine.size() ), config.getBudget() );

            const auto shared = std::ranges::count_if( mine, [&]( int token ) { return alone.contains( token ); } );
            fewest_shared = std::min<dim_t>( fewest_shared, shared + width - static_cast<dim_t>( mine.size() ) );
        }

        std::cout << std::format( "[ QSA prefill against decode ] at least {} of {} keys shared\n", fewest_shared, width );
        EXPECT_GE( fewest_shared, width * 98 / 100 );
    }
}
