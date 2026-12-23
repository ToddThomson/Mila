/**
 * @file ProfileModel.ixx
 * @brief General-purpose, non-interactive model profiling harness for Nsight.
 *
 * Loads a Llama, Gemma, Qwen 3.8 or Qwen 4 model and exercises one phase of the inference path
 * under a cudaProfilerApi capture region and an NVTX range, so Nsight Systems
 * can be run with --capture-range=cudaProfilerApi to profile only the measured
 * region (excluding model load and warmup). Greedy decode keeps runs
 * repeatable; --temperature > 0 switches to the stochastic sampler so its
 * kernel appears in the capture.
 *
 * Phases:
 *   prefill   generate() capped at one new token; prompt forward pass only.
 *   decode    full generate(); decode loop dominates a long generation.
 *   generate  full generate(); alias of decode with a separate label.
 *
 * Every phase runs through generate(), the entry a consumer calls. It streams
 * tokens through a callback and returns only a finish reason, so the profiler
 * reads prefill (call -> first token) and decode (first -> last token) from the
 * callback cadence. Prefill caps generation at one token, which generate() samples
 * from the prefill's own logits, so no decode step enters the prefill time.
 *
 * All Mila template instantiation (model loading via load) is confined
 * to this module interface unit. See [[feedback-build-in-vs]]: the latest VS2026
 * MSVC raises C2079 (basic_istream::sentry undefined) when a plain .cpp consumer
 * instantiates the readTensorBlob/seekg template, so model loading must live in
 * an .ixx. main.cpp only imports this module.
 */

module;

#include <cstdlib>
#include <cuda_runtime.h>
#include <cuda_profiler_api.h>

export module Profiling.ProfileModel;

import std;
import Mila;
import Profiling.NvtxRange;

#include "../../Tools/Measurement/Qwen4MeasuredNetwork.h"

namespace Mila::Profiling
{
    using namespace Mila::Dnn;
    using namespace Mila::Dnn::Compute;
    using namespace Mila::Data;

    enum class ModelFamily { Llama, Gemma, Qwen, Qwen4 };
    enum class Phase { Prefill, Decode, Generate };
    enum class Quantization { None, FP8, FP4, Q4_0, Plan };
    enum class Precision { BF16, FP32 };

    struct Options
    {
        ModelFamily model_family{ ModelFamily::Llama };
        std::filesystem::path model_path;
        std::filesystem::path tokenizer_path;
        Phase phase{ Phase::Decode };
        Quantization quantization{ Quantization::FP4 };
        Precision precision{ Precision::BF16 };
        std::string prompt{
            "Write a detailed essay about the history of computing and the people who shaped it." };
        std::size_t max_new_tokens{ 256 };
        std::size_t prefill_seq_len{ 0 };  // 0 => use the encoded prompt length
        float temperature{ 0.0f };  // 0 => greedy (repeatable); > 0 => stochastic sampler
        int warmup_runs{ 1 };
        int measured_runs{ 5 };
        bool ignore_eos{ false };
        std::size_t context_length{ 4096 };

        // Qwen 4 only: time prefills of these lengths at this chunk, which may be one no plan chooses.
        std::size_t prefill_chunk{ 0 };
        std::vector<std::size_t> prefill_lengths;
        KvCacheCompression kv_cache_compression{ KvCacheCompression::None };
    };

    const char* phaseName( Phase phase )
    {
        switch ( phase )
        {
            case Phase::Prefill:  return "prefill";
            case Phase::Decode:   return "decode";
            default:              return "generate";
        }
    }

    // Device VRAM poll. nvidia-smi cannot see committed VRAM under Windows WDDM
    // (it reports the idle baseline while a multi-GB model is resident), so the
    // reliable footprint reading is cudaMemGetInfo from inside the process. Printed
    // at baseline / after-load / after-run to bracket the chunk-scaled activation
    // budget the prefill chunk rule (choosePrefillChunk) works against.
    void printGpuMemory( const char* label )
    {
        std::size_t free_bytes = 0;
        std::size_t total_bytes = 0;
        const cudaError_t status = cudaMemGetInfo( &free_bytes, &total_bytes );

        if ( status != cudaSuccess )
        {
            std::cout << std::format( "[mem] {}: cudaMemGetInfo failed ({})\n",
                label, cudaGetErrorString( status ) );
            return;
        }

        constexpr double mib = 1024.0 * 1024.0;
        const std::size_t used_bytes = total_bytes - free_bytes;

        std::cout << std::format(
            "[mem] {}: used={:.0f} MiB  free={:.0f} MiB  total={:.0f} MiB\n",
            label, used_bytes / mib, free_bytes / mib, total_bytes / mib );
    }

    // Model-load timing: wall time plus the effective end-to-end throughput
    // (checkpoint bytes on disk / wall). The checkpoint is BF16 (~4x the resident
    // FP4 weights), so this throughput is the efficiency of the whole read -> H2D ->
    // on-device-quantize pipeline. A number well under the disk's sequential-read
    // ceiling points at the read/transfer stage, not the (device) quantize -- which
    // is what tells us whether a load-time optimization has anything to bite on.
    void reportLoad( const std::filesystem::path& model_path, double load_ms )
    {
        constexpr double gib = 1024.0 * 1024.0 * 1024.0;

        std::error_code ec;
        const auto bytes = std::filesystem::file_size( model_path, ec );

        if ( ec )
        {
            std::cout << std::format( "[load] wall_ms={:.1f}  (checkpoint size unavailable: {})\n",
                load_ms, ec.message() );
            return;
        }

        const double gib_bytes = static_cast<double>( bytes ) / gib;
        const double gib_per_s = gib_bytes / ( load_ms / 1000.0 );

        std::cout << std::format(
            "[load] wall_ms={:.1f}  checkpoint={:.2f} GiB  throughput={:.2f} GiB/s\n",
            load_ms, gib_bytes, gib_per_s );
    }

    // Background high-water sampler for a single scoped window (e.g. model load).
    // The three point-polls (baseline/after-load/after-run) miss any transient that
    // allocates and frees inside the window -- the quantize-on-load BF16 staging and
    // the pinned/mmap load buffers do exactly that. This thread polls cudaMemGetInfo
    // every few ms and reports the peak device usage (min free) it observed, which is
    // the only in-process way to catch a load-time VRAM spike (nvidia-smi is blind
    // under WDDM).
    class VramHighWaterSampler
    {
    public:
        VramHighWaterSampler() = default;
        VramHighWaterSampler( const VramHighWaterSampler& ) = delete;
        VramHighWaterSampler& operator=( const VramHighWaterSampler& ) = delete;

        // A load that throws -- a refused deployment -- unwinds past stopAndReport(), and destroying a
        // joinable std::thread calls std::terminate, which lost the refusal's message.
        ~VramHighWaterSampler()
        {
            stop();
        }

        void start()
        {
            stop_.store( false, std::memory_order_relaxed );
            worker_ = std::thread( [this]
            {
                cudaSetDevice( 0 );

                while ( !stop_.load( std::memory_order_relaxed ) )
                {
                    std::size_t free_bytes = 0;
                    std::size_t total_bytes = 0;

                    if ( cudaMemGetInfo( &free_bytes, &total_bytes ) == cudaSuccess )
                    {
                        total_bytes_ = total_bytes;

                        if ( free_bytes < min_free_bytes_ )
                            min_free_bytes_ = free_bytes;

                        // Largest transient freed: track the running peak usage and the
                        // deepest drop below it. A buffer allocated then freed EARLY in load
                        // (before the resident set is fully built) never shows as the global
                        // max-used, but it does show as a drawdown -- running_peak climbs over
                        // it, then usage drops when it is freed. max_drawdown == the biggest
                        // such alloc/free (the "~2 GB returned" the user sees in Task Manager).
                        const std::size_t used = total_bytes - free_bytes;

                        if ( used > running_peak_used_ )
                            running_peak_used_ = used;

                        const std::size_t drawdown = running_peak_used_ - used;

                        if ( drawdown > max_drawdown_bytes_ )
                            max_drawdown_bytes_ = drawdown;
                    }

                    std::this_thread::sleep_for( std::chrono::milliseconds( 3 ) );
                }
            } );
        }

        void stopAndReport( const char* label )
        {
            stop();

            constexpr double mib = 1024.0 * 1024.0;
            const std::size_t peak_used = ( total_bytes_ > min_free_bytes_ )
                ? total_bytes_ - min_free_bytes_ : 0;

            std::cout << std::format(
                "[mem-peak] {}: peak used={:.0f} MiB  min free={:.0f} MiB  "
                "largest transient freed={:.0f} MiB  (sampled @3ms)\n",
                label, peak_used / mib, min_free_bytes_ / mib, max_drawdown_bytes_ / mib );
        }

    private:
        void stop()
        {
            stop_.store( true, std::memory_order_relaxed );

            if ( worker_.joinable() )
                worker_.join();
        }

        std::thread worker_;
        std::atomic<bool> stop_{ false };
        // Written only by the worker thread; read after join() -- no data race.
        std::size_t min_free_bytes_{ std::numeric_limits<std::size_t>::max() };
        std::size_t total_bytes_{ 0 };
        std::size_t running_peak_used_{ 0 };
        std::size_t max_drawdown_bytes_{ 0 };
    };

    void printUsage( const char* program )
    {
        std::cerr
            << "Usage: " << program << " [options]\n"
            << "  --model           llama | gemma | qwen | qwen4. Default: llama.\n"
            << "  --phase           prefill | decode | generate.  Default: decode.\n"
            << "  --quantization    none | fp8 | fp4 | q4_0 | plan (bf16 only). plan = qwen only;\n"
            << "                    qwen4 takes none or q4_0 (its experts; the plan splits them).\n"
            << "                                                  Default: fp4.\n"
            << "  --precision       bf16 | fp32 (llama only).     Default: bf16.\n"
            << "  --model-path      Weights file. Default: per --model family.\n"
            << "  --tokenizer       Tokenizer file. Default: per --model family.\n"
            << "  --prompt          Prompt text (decode/generate, and prefill unless --seq-len).\n"
            << "  --tokens          Max new tokens for decode/generate. Default: 256.\n"
            << "  --seq-len         Use this many random tokens instead of the prompt; for decode/generate\n"
            << "                    it is the context depth the tokens are generated at.\n"
            << "  --ignore-eos      Generate --tokens tokens even past an end-of-sequence token.\n"
            << "  --temperature     0 = greedy (repeatable); > 0 profiles the stochastic sampler. Default: 0.\n"
            << "  --warmup          Unmeasured priming runs before the measured runs. Default: 1.\n"
            << "  --runs            Measured runs. Default: 5.\n"
            << "  --context-length  Max sequence length allocated at load. Default: 4096.\n"
            << "  --prefill-chunk   Rows of a prefill chunk, for qwen4 with q4_0: times --prefill-lengths at it, with\n"
            << "                    the experts on the card that its memory leaves room for.\n"
            << "  --prefill-lengths Prompt lengths to time, comma separated, of random tokens.\n"
            << "  --kv-cache        bf16 | fp8. fp8 = every Llama layer, Gemma's global layers; Qwen refuses it.\n"
            << "                                                  Default: bf16.\n";
    }

    [[noreturn]] void argError( const std::string& message )
    {
        throw std::invalid_argument( message );
    }

    std::size_t parseSize( std::string_view value, const char* flag )
    {
        std::size_t result = 0;
        const auto status = std::from_chars( value.data(), value.data() + value.size(), result );

        if ( status.ec != std::errc{} )
            argError( std::format( "{} expects a non-negative integer, got '{}'", flag, value ) );

        return result;
    }

    float parseFloat( std::string_view value, const char* flag )
    {
        float result = 0.0f;
        const auto status = std::from_chars( value.data(), value.data() + value.size(), result );

        if ( status.ec != std::errc{} )
            argError( std::format( "{} expects a number, got '{}'", flag, value ) );

        return result;
    }

    Options parseArgs( int argc, char** argv )
    {
        Options options;

        for ( int i = 1; i < argc; ++i )
        {
            std::string_view arg = argv[ i ];

            auto nextValue = [&]( const char* flag ) -> std::string_view
            {
                if ( i + 1 >= argc )
                    argError( std::format( "{} requires a value", flag ) );

                return argv[ ++i ];
            };

            if ( arg == "--model" )
            {
                std::string_view value = nextValue( "--model" );

                if ( value == "llama" )
                    options.model_family = ModelFamily::Llama;
                else if ( value == "gemma" )
                    options.model_family = ModelFamily::Gemma;
                else if ( value == "qwen" )
                    options.model_family = ModelFamily::Qwen;
                else if ( value == "qwen4" )
                    options.model_family = ModelFamily::Qwen4;
                else
                    argError( std::format( "Unknown --model '{}'. Expected llama, gemma, qwen or qwen4.", value ) );
            }
            else if ( arg == "--phase" )
            {
                std::string_view value = nextValue( "--phase" );

                if ( value == "prefill" )
                    options.phase = Phase::Prefill;
                else if ( value == "decode" )
                    options.phase = Phase::Decode;
                else if ( value == "generate" )
                    options.phase = Phase::Generate;
                else
                    argError( std::format( "Unknown --phase '{}'. Expected prefill, decode, or generate.", value ) );
            }
            else if ( arg == "--quantization" )
            {
                std::string_view value = nextValue( "--quantization" );

                if ( value == "none" )
                    options.quantization = Quantization::None;
                else if ( value == "fp8" )
                    options.quantization = Quantization::FP8;
                else if ( value == "fp4" )
                    options.quantization = Quantization::FP4;
                else if ( value == "q4_0" )
                    options.quantization = Quantization::Q4_0;
                else if ( value == "plan" )
                    options.quantization = Quantization::Plan;
                else
                    argError( std::format( "Unknown --quantization '{}'. Expected none, fp8, fp4, q4_0, or plan.", value ) );
            }
            else if ( arg == "--precision" )
            {
                std::string_view value = nextValue( "--precision" );

                if ( value == "bf16" )
                    options.precision = Precision::BF16;
                else if ( value == "fp32" )
                    options.precision = Precision::FP32;
                else
                    argError( std::format( "Unknown --precision '{}'. Expected bf16 or fp32.", value ) );
            }
            else if ( arg == "--model-path" )
            {
                options.model_path = nextValue( "--model-path" );
            }
            else if ( arg == "--tokenizer" )
            {
                options.tokenizer_path = nextValue( "--tokenizer" );
            }
            else if ( arg == "--prompt" )
            {
                options.prompt = nextValue( "--prompt" );
            }
            else if ( arg == "--tokens" )
            {
                options.max_new_tokens = parseSize( nextValue( "--tokens" ), "--tokens" );

                if ( options.max_new_tokens == 0 )
                    argError( "--tokens must be greater than zero" );
            }
            else if ( arg == "--seq-len" )
            {
                options.prefill_seq_len = parseSize( nextValue( "--seq-len" ), "--seq-len" );
            }
            else if ( arg == "--temperature" )
            {
                options.temperature = parseFloat( nextValue( "--temperature" ), "--temperature" );

                if ( options.temperature < 0.0f )
                    argError( "--temperature must be non-negative" );
            }
            else if ( arg == "--warmup" )
            {
                options.warmup_runs = static_cast<int>( parseSize( nextValue( "--warmup" ), "--warmup" ) );
            }
            else if ( arg == "--runs" )
            {
                options.measured_runs = static_cast<int>( parseSize( nextValue( "--runs" ), "--runs" ) );

                if ( options.measured_runs == 0 )
                    argError( "--runs must be greater than zero" );
            }
            else if ( arg == "--ignore-eos" )
            {
                options.ignore_eos = true;
            }
            else if ( arg == "--context-length" )
            {
                options.context_length = parseSize( nextValue( "--context-length" ), "--context-length" );

                if ( options.context_length == 0 )
                    argError( "--context-length must be greater than zero" );
            }
            else if ( arg == "--prefill-chunk" )
            {
                options.prefill_chunk = parseSize( nextValue( "--prefill-chunk" ), "--prefill-chunk" );
            }
            else if ( arg == "--prefill-lengths" )
            {
                for ( const auto part : std::views::split( nextValue( "--prefill-lengths" ), ',' ) )
                    options.prefill_lengths.push_back( parseSize( std::string_view( part ), "--prefill-lengths" ) );
            }
            else if ( arg == "--kv-cache" )
            {
                std::string_view value = nextValue( "--kv-cache" );

                if ( value == "bf16" )
                    options.kv_cache_compression = KvCacheCompression::None;
                else if ( value == "fp8" )
                    options.kv_cache_compression = KvCacheCompression::FP8;
                else
                    argError( std::format( "Unknown --kv-cache '{}'. Expected bf16 or fp8.", value ) );
            }
            else if ( arg == "--help" || arg == "-h" )
            {
                printUsage( argv[ 0 ] );
                std::exit( EXIT_SUCCESS );
            }
            else
            {
                argError( std::format( "Unknown option '{}'", arg ) );
            }
        }

        const std::filesystem::path models_dir( MODELS_DIR );

        if ( options.model_path.empty() )
        {
            switch ( options.model_family )
            {
                case ModelFamily::Gemma:
                    options.model_path = models_dir / "Gemma" / "gemma4_12b_it_bf16.bin";
                    break;

                case ModelFamily::Qwen:
                    options.model_path = models_dir / "Qwen" / "qwen38_27b_bf16.bin";
                    break;

                case ModelFamily::Qwen4:
                    options.model_path = models_dir / "Qwen4" / "qwen4_35b_a3b" / "qwen4_35b_a3b_bf16.bin";
                    break;

                default:
                    options.model_path = models_dir / "llama" / "llama31_8b_instruct_bf16.bin";
                    break;
            }
        }

        if ( options.tokenizer_path.empty() )
        {
            switch ( options.model_family )
            {
                case ModelFamily::Gemma:
                    options.tokenizer_path = models_dir / "Gemma" / "gemma_tokenizer.bin";
                    break;

                // Qwen 4 35B-A3B's tokenizer is Qwen 3.8's.
                case ModelFamily::Qwen:
                case ModelFamily::Qwen4:
                    options.tokenizer_path = models_dir / "Qwen" / "qwen38_tokenizer.bin";
                    break;

                default:
                    options.tokenizer_path = models_dir / "llama" / "llama32_tokenizer.bin";
                    break;
            }
        }

        return options;
    }

    // `length` tokens drawn uniformly from the vocabulary, as llama-bench draws its own. One token
    // repeated would route every row of a mixture of experts to the same few experts and time a
    // fraction of the bank. The seed is fixed, so every run does the same work.
    std::vector<std::int32_t> syntheticTokens( std::size_t vocabulary_size, std::size_t length )
    {
        std::mt19937 generator( 20260930u );
        std::uniform_int_distribution<std::int32_t> vocabulary( 0, static_cast<std::int32_t>( vocabulary_size ) - 1 );
        std::vector<std::int32_t> tokens( length );

        for ( std::int32_t& token : tokens )
            token = vocabulary( generator );

        return tokens;
    }

    // Shared phase driver. Model families differ only in construction; every phase
    // is measured through generate(), the public entry a consumer calls, so the
    // phases are family-agnostic and no family needs a profiling-only accessor.
    template<typename TModel>
    void runPhases( TModel& model, const Options& options, const std::vector<std::int32_t>& prompt_tokens,
        std::size_t vocabulary_size )
    {
        if ( options.phase == Phase::Prefill )
        {
            // --seq-len overrides the prompt, so prefill cost is measured at a fixed length
            // independent of the tokenizer.
            const std::vector<std::int32_t> prefill_tokens = options.prefill_seq_len > 0
                ? syntheticTokens( vocabulary_size, options.prefill_seq_len )
                : prompt_tokens;

            // Measured through generate(), the entry a consumer actually has: the first
            // token cannot be produced until the prompt forward pass has completed, so
            // call -> first token IS the prefill. max_new_tokens = 1 buys that boundary
            // for one decode step, which is under a percent of a long prompt.
            //
            // SALT: prefill reuses a matching KV prefix (prefillFrom( input, reuse )), so
            // an unsalted repeat run would measure a cache hit and report it as prefill.
            // Varying the first token forces a full prefill every run.
            auto timedPrefill = [&]( int run_index ) -> float
            {
                std::vector<std::int32_t> tokens = prefill_tokens;

                // Measured 2026-09-12: without this line the same config reports 49.96 ms
                // instead of 12914.53 ms -- runs after the first reuse the whole prefix and
                // do no prefill at all. The salt is load-bearing, not a precaution.
                if ( !tokens.empty() )
                    tokens[ 0 ] = run_index + 1;

                Mila::Dnn::GenerateParams gen_params;
                gen_params.max_new_tokens = 1;
                gen_params.sampling.temperature = 0.0f;
                gen_params.sampling.top_k = 0;

                const auto start = std::chrono::high_resolution_clock::now();
                auto first_token_time = start;
                bool produced = false;

                {
                    Mila::Profiling::NvtxRange range( "prefill" );
                    [[maybe_unused]] const auto status = model.generate(
                        tokens,
                        [&]( std::int32_t )
                        {
                            if ( !produced )
                            {
                                first_token_time = std::chrono::high_resolution_clock::now();
                                produced = true;
                            }
                        },
                        gen_params,
                        {} );
                }

                // on_token does not fire for EOS, so fall back to the call boundary
                // rather than silently reporting a zero.
                if ( !produced )
                    first_token_time = std::chrono::high_resolution_clock::now();

                return std::chrono::duration<float, std::milli>( first_token_time - start ).count();
            };

            std::cout << std::format(
                "[prefill] seq_len={} context_length={} warmup_runs={}\n",
                prefill_tokens.size(), options.context_length, options.warmup_runs );

            // One monotonic salt across warmup, measured and capture runs, so no run
            // can reuse an earlier run's prefix.
            int salt = 0;

            for ( int run = 0; run < options.warmup_runs; ++run )
                timedPrefill( salt++ );

            // Report min (least noise) and mean. The tax-gone sweep (GqaFlashAttention.md
            // 10, item 2) reads min_ms across context lengths -- a flat curve means the
            // over-allocation tax is gone.
            float min_ms = std::numeric_limits<float>::max();
            float sum_ms = 0.0f;
            std::string run_ms;

            for ( int run = 0; run < options.measured_runs; ++run )
            {
                const float ms = timedPrefill( salt++ );
                min_ms = std::min( min_ms, ms );
                sum_ms += ms;
                run_ms += std::format( "{}{:.2f}", run == 0 ? "" : ",", ms );
            }

            std::cout << std::format(
                "[prefill] runs={} min_ms={:.2f} mean_ms={:.2f} run_ms={}\n",
                options.measured_runs, min_ms, sum_ms / options.measured_runs, run_ms );

            // Final capture run for Nsight (--capture-range=cudaProfilerApi): the
            // attribution split (attention vs linear GEMM vs launch gaps) is read here.
            cudaProfilerStart();
            timedPrefill( salt++ );
            cudaProfilerStop();

            return;
        }

        // Greedy decode (temperature 0, top_k disabled) makes the generated token
        // sequence deterministic so successive runs and captures are repeatable.
        // --temperature > 0 keeps the library sampling defaults active so the
        // stochastic sampler kernel shows up in the capture instead of argmax.
        //
        // --seq-len replaces the prompt with that many dummy tokens: the depth the tokens
        // are generated at. The same salt as prefill keeps every run from reusing the
        // previous run's KV prefix, so each run fills its depth itself.
        int salt = 0;

        auto runGeneration = [&]( const char* label, bool profiled ) -> float
        {
            std::size_t produced = 0;

            std::vector<std::int32_t> tokens = prompt_tokens;

            if ( options.prefill_seq_len > 0 )
            {
                tokens = syntheticTokens( vocabulary_size, options.prefill_seq_len );
                tokens[ 0 ] = ++salt;
            }

            if ( profiled )
                cudaProfilerStart();

            Mila::Dnn::GenerateParams gen_params;
            gen_params.max_new_tokens = static_cast<int>( options.max_new_tokens );
            gen_params.sampling.temperature = options.temperature;

            if ( options.temperature == 0.0f )
                gen_params.sampling.top_k = 0;

            // A stop set holding only an id no vocabulary has: nothing ends the run early.
            if ( options.ignore_eos )
                gen_params.stop_tokens = { -1 };

            // The library streams tokens and returns only a finish reason; the profiler
            // measures timing from the callback cadence (prefill = call -> first token,
            // decode = first -> last token).
            const auto call_start = std::chrono::high_resolution_clock::now();
            auto first_token_time = call_start;
            auto last_token_time = call_start;

            {
                Mila::Profiling::NvtxRange range( label );
                [[maybe_unused]] const auto status = model.generate(
                    tokens,
                    [&]( std::int32_t )
                    {
                        const auto now = std::chrono::high_resolution_clock::now();
                        if ( produced == 0 )
                            first_token_time = now;
                        last_token_time = now;
                        ++produced;
                    },
                    gen_params,
                    {} );
            }

            if ( profiled )
                cudaProfilerStop();

            const std::size_t decode_tokens = produced > 0 ? produced - 1 : 0;
            const float prefill_ms =
                std::chrono::duration<float, std::milli>( first_token_time - call_start ).count();
            const float decode_ms =
                std::chrono::duration<float, std::milli>( last_token_time - first_token_time ).count();
            const float decode_tok_per_s =
                ( decode_ms > 0.0f && decode_tokens > 0 )
                ? static_cast<float>( decode_tokens ) / ( decode_ms / 1000.0f )
                : 0.0f;

            std::cout << std::format(
                "[{}] prompt_tokens={} tokens_generated={} prefill_ms={:.2f} "
                "decode_ms={:.2f} decode_tok_per_s={:.2f}\n",
                label,
                tokens.size(),
                produced,
                prefill_ms,
                decode_ms,
                decode_tok_per_s );

            return decode_tok_per_s;
        };

        std::cout << std::format(
            "[{}] prompt_tokens={} max_new_tokens={} temperature={} warmup_runs={} runs={}\n",
            phaseName( options.phase ),
            options.prefill_seq_len > 0 ? options.prefill_seq_len : prompt_tokens.size(),
            options.max_new_tokens, options.temperature, options.warmup_runs, options.measured_runs );

        for ( int run = 0; run < options.warmup_runs; ++run )
            runGeneration( "warmup", false );

        const char* measured_label = options.phase == Phase::Decode ? "decode_measured" : "generate_measured";
        float sum_tok_per_s = 0.0f;
        std::string run_tok_per_s;

        // Only the first measured run is captured, so an Nsight trace holds one generation.
        for ( int run = 0; run < options.measured_runs; ++run )
        {
            const float tok_per_s = runGeneration( measured_label, run == 0 );
            sum_tok_per_s += tok_per_s;
            run_tok_per_s += std::format( "{}{:.2f}", run == 0 ? "" : ",", tok_per_s );
        }

        std::cout << std::format(
            "[{}] runs={} mean_tok_per_s={:.2f} run_tok_per_s={}\n",
            phaseName( options.phase ), options.measured_runs, sum_tok_per_s / options.measured_runs, run_tok_per_s );
    }

    void printDeploymentPlan( const Deployment::DeploymentPlan& plan )
    {
        const auto& footprint = plan.footprint();
        constexpr double kMiB = 1024.0 * 1024.0;

        std::cout << std::format(
            "[plan] prefill chunk {} (largest the context admits {}), free at reading {:.0f} MiB, footprint {:.0f} MiB: "
            "parameters {:.0f}, state {:.0f}, scratch {:.0f}\n",
            plan.prefillChunkRows(), plan.prefillChunking().unconstrained_chunk_rows,
            plan.reading().free_bytes / kMiB, footprint.totalDeviceBytes() / kMiB,
            footprint.device_parameter_bytes / kMiB, footprint.device_state_bytes / kMiB,
            footprint.device_scratch_bytes / kMiB );
    }

    template<TensorDataType TPrecision>
    void runProfileLlama( const Options& options )
    {
        using Model = LlamaModel<DeviceType::Cuda, TPrecision>;

        LlamaModelConfig model_config( options.context_length );

        if ( options.quantization == Quantization::FP8 )
            model_config.withFP8Quantization();
        else if ( options.quantization == Quantization::FP4 )
            model_config.withFP4Quantization();
        else if ( options.quantization == Quantization::Q4_0 )
            model_config.withQ4_0Quantization();

        model_config.withKvCacheCompression( options.kv_cache_compression );

        const DeviceId device{ DeviceType::Cuda, 0 };

        std::cout << "Loading model: " << options.model_path << "\n";

        VramHighWaterSampler load_sampler;
        load_sampler.start();
        const auto load_start = std::chrono::high_resolution_clock::now();

        // IIFE so the NVTX "model_load" range covers exactly the load (visible under
        // nsys for the H2D memcpy breakdown) while keeping model in the outer scope.
        auto model = [&]
        {
            NvtxRange range( "model_load" );
            return Model::load( options.model_path, model_config, device );
        }();

        const double load_ms = std::chrono::duration<double, std::milli>(
            std::chrono::high_resolution_clock::now() - load_start ).count();

        std::cout << "Model loaded.\n";
        reportLoad( options.model_path, load_ms );
        load_sampler.stopAndReport( "during load window (transient high-water)" );
        std::cout << model->toString();
        printGpuMemory( "after model load (weights + KV cache + prefill workspace)" );
        printDeploymentPlan( model->getDeploymentPlan() );

        auto tokenizer = BpeTokenizer::loadLlama32( options.tokenizer_path );
        const auto encoded = tokenizer->encode( options.prompt );
        const std::vector<std::int32_t> prompt_tokens( encoded.begin(), encoded.end() );

        runPhases( *model, options, prompt_tokens, tokenizer->getVocabSize() );

        printGpuMemory( "after run (includes cuBLASLt workspace growth)" );
    }

    template<TensorDataType TPrecision>
    void runProfileGemma( const Options& options )
    {
        using Model = GemmaModel<DeviceType::Cuda, TPrecision>;

        GemmaModelConfig model_config( options.context_length );

        if ( options.quantization == Quantization::FP8 )
            model_config.withFP8Quantization();
        else if ( options.quantization == Quantization::FP4 )
            model_config.withFP4Quantization();
        else if ( options.quantization == Quantization::Q4_0 )
            model_config.withQ4_0Quantization();

        model_config.withKvCacheCompression( options.kv_cache_compression );

        const DeviceId device{ DeviceType::Cuda, 0 };

        std::cout << "Loading model: " << options.model_path << "\n";

        VramHighWaterSampler load_sampler;
        load_sampler.start();
        const auto load_start = std::chrono::high_resolution_clock::now();

        // IIFE so the NVTX "model_load" range covers exactly the load (visible under
        // nsys for the H2D memcpy breakdown) while keeping model in the outer scope.
        auto model = [&]
        {
            NvtxRange range( "model_load" );
            return Model::load( options.model_path, model_config, device );
        }();

        const double load_ms = std::chrono::duration<double, std::milli>(
            std::chrono::high_resolution_clock::now() - load_start ).count();

        std::cout << "Model loaded.\n";
        reportLoad( options.model_path, load_ms );
        load_sampler.stopAndReport( "during load window (transient high-water)" );
        std::cout << model->toString();
        printGpuMemory( "after model load (weights + KV cache + prefill workspace)" );

        printDeploymentPlan( model->getDeploymentPlan() );

        auto tokenizer = BpeTokenizer::loadGemma( options.tokenizer_path );
        const auto encoded = tokenizer->encode( options.prompt );
        const std::vector<std::int32_t> prompt_tokens( encoded.begin(), encoded.end() );

        runPhases( *model, options, prompt_tokens, tokenizer->getVocabSize() );

        printGpuMemory( "after run (includes cuBLASLt workspace growth)" );
    }

    template<TensorDataType TPrecision>
    void runProfileQwen( const Options& options )
    {
        using Model = QwenModel<DeviceType::Cuda, TPrecision>;

        QwenModelConfig model_config( options.context_length );

        if ( options.quantization == Quantization::FP8 )
            model_config.withFP8Quantization();
        else if ( options.quantization == Quantization::FP4 )
            model_config.withFP4Quantization();
        else if ( options.quantization == Quantization::Plan )
            model_config.withPrecisionPlan();

        model_config.withKvCacheCompression( options.kv_cache_compression );

        const DeviceId device{ DeviceType::Cuda, 0 };

        std::cout << "Loading model: " << options.model_path << "\n";

        VramHighWaterSampler load_sampler;
        load_sampler.start();
        const auto load_start = std::chrono::high_resolution_clock::now();

        // IIFE so the NVTX "model_load" range covers exactly the load (visible under
        // nsys for the H2D memcpy breakdown) while keeping model in the outer scope.
        auto model = [&]
        {
            NvtxRange range( "model_load" );
            return Model::load( options.model_path, model_config, device );
        }();

        const double load_ms = std::chrono::duration<double, std::milli>(
            std::chrono::high_resolution_clock::now() - load_start ).count();

        std::cout << "Model loaded.\n";
        reportLoad( options.model_path, load_ms );
        load_sampler.stopAndReport( "during load window (transient high-water)" );
        std::cout << model->toString();
        printGpuMemory( "after model load (weights + KV cache + prefill workspace)" );
        printDeploymentPlan( model->getDeploymentPlan() );

        auto tokenizer = BpeTokenizer::loadQwen( options.tokenizer_path );
        const auto encoded = tokenizer->encode( options.prompt );
        const std::vector<std::int32_t> prompt_tokens( encoded.begin(), encoded.end() );

        runPhases( *model, options, prompt_tokens, tokenizer->getVocabSize() );

        printGpuMemory( "after run (includes cuBLASLt workspace growth)" );
    }

    /// Prefills timed at the network, where the chunk can be one the planner does not offer.
    template<Quant::KvCache::KvCachePolicy TKvCachePolicy>
    void timeQwen4PrefillChunk( const Options& options )
    {
        using Model = Qwen4Model<DeviceType::Cuda, TensorDataType::BF16>;
        using Network = Qwen4Transformer<DeviceType::Cuda, TensorDataType::BF16, Quant::Weight::PerGroupInt4<32>, EmbeddingTableResidency::File, TKvCachePolicy>;

        if ( options.quantization != Quantization::Q4_0 || options.prefill_lengths.empty() )
            throw std::invalid_argument( "--prefill-chunk takes --quantization q4_0 and --prefill-lengths" );

        Mila::Deployment::DeploymentRequest request;
        request.withWeightQuantization( WeightQuantization::Q4_0 )
            .withKvCacheCompression( options.kv_cache_compression )
            .withContextLength( static_cast<dim_t>( options.context_length ) );

        const DeviceId device{ DeviceType::Cuda, 0 };
        Serialization::WeightsReader reader( options.model_path );
        const auto config = Qwen4Config::fromModelSettings( reader.getModelSettings() );
        const auto network = Measurement::buildQwen4MeasuredNetwork<Network, Model>( options.model_path, config, request,
            static_cast<dim_t>( options.prefill_chunk ) );

        printGpuMemory( "after load" );

        for ( const std::size_t length : options.prefill_lengths )
        {
            const auto tokens = syntheticTokens( static_cast<std::size_t>( config.getVocabSize() ), length );
            Tensor<TensorDataType::INT32, CudaDeviceMemoryResource> input( device, shape_t{ 1, static_cast<dim_t>( length ) } );

            if ( cudaMemcpy( input.rawData(), tokens.data(), tokens.size() * sizeof( std::int32_t ), cudaMemcpyHostToDevice ) != cudaSuccess )
                throw std::runtime_error( "the prompt could not be copied to the device" );

            std::string runs;
            double fastest = std::numeric_limits<double>::max();

            for ( int run = 0; run < options.warmup_runs + options.measured_runs; ++run )
            {
                cudaDeviceSynchronize();

                // From position 0 the network starts over, so every run does the whole prompt.
                const auto start = std::chrono::steady_clock::now();
                network->prefill( input );
                cudaDeviceSynchronize();
                const double milliseconds = std::chrono::duration<double, std::milli>( std::chrono::steady_clock::now() - start ).count();

                if ( run < options.warmup_runs )
                    continue;

                fastest = std::min( fastest, milliseconds );
                runs += std::format( " {:.0f}", milliseconds );
            }

            std::cout << std::format( "[prefill] chunk={} tokens={} fastest_ms={:.0f} tokens/s={:.0f} runs:{}\n", options.prefill_chunk,
                length, fastest, 1000.0 * static_cast<double>( length ) / fastest, runs ) << std::flush;
        }

        printGpuMemory( "after run" );
    }

    /// Qwen 4 is planned, not fixed: with Q4_0 experts the plan holds as many on the card as its context leaves room
    /// for and the rest in pinned host memory, as Qwen4Model::load does for any caller.
    template<TensorDataType TPrecision>
    void runProfileQwen4( const Options& options )
    {
        using Model = Qwen4Model<DeviceType::Cuda, TPrecision>;

        if ( options.prefill_chunk > 0 )
        {
            return options.kv_cache_compression == KvCacheCompression::FP8
                ? timeQwen4PrefillChunk<Quant::KvCache::PerTokenKvFp8<>>( options )
                : timeQwen4PrefillChunk<Quant::KvCache::NoKvCompression>( options );
        }

        if ( options.quantization != Quantization::None && options.quantization != Quantization::Q4_0 )
            throw std::invalid_argument( "--model qwen4 takes --quantization none or q4_0" );

        Qwen4ModelConfig model_config( options.context_length );

        if ( options.quantization == Quantization::Q4_0 )
            model_config.withWeightQuantization( WeightQuantization::Q4_0 );

        model_config.withKvCacheCompression( options.kv_cache_compression );

        const DeviceId device{ DeviceType::Cuda, 0 };

        std::cout << "Loading model: " << options.model_path << "\n";

        VramHighWaterSampler load_sampler;
        load_sampler.start();
        const auto load_start = std::chrono::high_resolution_clock::now();

        auto model = [&]
        {
            NvtxRange range( "model_load" );
            return Model::load( options.model_path, model_config, device );
        }();

        const double load_ms = std::chrono::duration<double, std::milli>(
            std::chrono::high_resolution_clock::now() - load_start ).count();

        std::cout << "Model loaded.\n";
        reportLoad( options.model_path, load_ms );
        load_sampler.stopAndReport( "during load window (transient high-water)" );
        printGpuMemory( "after model load (weights + KV cache + prefill workspace)" );
        printDeploymentPlan( model->getDeploymentPlan() );

        if ( const auto on_device = model->getDeploymentPlan().expertsOnDevice() )
            std::cout << std::format( "[plan] {} experts a layer on the device, the rest in pinned host memory\n", *on_device );

        auto tokenizer = BpeTokenizer::loadQwen( options.tokenizer_path );
        const auto encoded = tokenizer->encode( options.prompt );
        const std::vector<std::int32_t> prompt_tokens( encoded.begin(), encoded.end() );

        runPhases( *model, options, prompt_tokens, tokenizer->getVocabSize() );

        printGpuMemory( "after run" );
    }

    export int profileMain( int argc, char** argv )
    {
        try
        {
            Mila::initialize();

            printGpuMemory( "baseline (after init, before model load)" );

            const Options options = parseArgs( argc, argv );

            if ( !std::filesystem::exists( options.model_path ) )
            {
                std::cerr << "Error: model file not found: " << options.model_path << "\n";
                return EXIT_FAILURE;
            }

            if ( !std::filesystem::exists( options.tokenizer_path ) )
            {
                std::cerr << "Error: tokenizer file not found: " << options.tokenizer_path << "\n";
                return EXIT_FAILURE;
            }

            // A precision plan allocates weight bits per role from a pre-quantized
            // artifact; only Qwen 3.8 ships one.
            if ( options.quantization == Quantization::Plan
                 && options.model_family != ModelFamily::Qwen )
            {
                std::cerr << "Error: --quantization plan requires --model qwen.\n";
                return EXIT_FAILURE;
            }

            if ( options.precision == Precision::FP32 )
            {
                if ( options.quantization != Quantization::None )
                {
                    std::cerr << "Error: --quantization fp8/fp4 requires --precision bf16.\n";
                    return EXIT_FAILURE;
                }

                // GemmaModel and QwenModel are only instantiated at BF16 anywhere in the
                // tree (Chat is BF16-only); keep FP32 Llama-only rather than grow a new
                // instantiation.
                if ( options.model_family != ModelFamily::Llama )
                {
                    std::cerr << "Error: only --model llama supports --precision fp32.\n";
                    return EXIT_FAILURE;
                }

                runProfileLlama<TensorDataType::FP32>( options );
            }
            else if ( options.model_family == ModelFamily::Gemma )
            {
                runProfileGemma<TensorDataType::BF16>( options );
            }
            else if ( options.model_family == ModelFamily::Qwen )
            {
                runProfileQwen<TensorDataType::BF16>( options );
            }
            else if ( options.model_family == ModelFamily::Qwen4 )
            {
                runProfileQwen4<TensorDataType::BF16>( options );
            }
            else
            {
                runProfileLlama<TensorDataType::BF16>( options );
            }

            return EXIT_SUCCESS;
        }
        catch ( const std::exception& e )
        {
            std::cerr << "Fatal error: " << e.what() << "\n";
            return EXIT_FAILURE;
        }
    }
}
