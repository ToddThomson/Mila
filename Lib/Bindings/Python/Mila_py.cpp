/**
 * @file Mila_py.cpp
 * @brief pybind11 entry point for the MilaPy extension.
 *
 * This TU deliberately does NOT `import Mila;`. The latest VS2026 MSVC raises
 * C2079 (basic_istream::sentry undefined) whenever Mila is imported into an
 * ordinary .cpp alongside std includes such as <string>. All Mila access goes
 * through the std-only opaque handles exported by Mila.Bindings. See
 * [[feedback-build-in-vs]].
 */

#include <pybind11/pybind11.h>
#include <pybind11/functional.h>
#include <pybind11/stl.h>

#include <cstddef>
#include <cstdint>
#include <format>
#include <map>
#include <memory>
#include <optional>
#include <stop_token>
#include <string>
#include <variant>
#include <vector>

import Mila.Bindings;
import Mila.Bindings.Runtime;
import Mila.Bindings.Deployment;
import Mila.Bindings.ChatProtocol;

namespace py = pybind11;

/// What Python passes as a context length: a number of tokens, or "auto".
using ContextLengthArgument = std::variant<int64_t, std::string>;

/**
 * @brief A context length as the sessions take it: a positive number, or nullopt for "auto".
 *
 * Raises ValueError for anything else, before any file is opened.
 */
static std::optional<int64_t> parseContextLength( const ContextLengthArgument& argument )
{
    if ( const auto* text = std::get_if<std::string>( &argument ) )
    {
        if ( *text == "auto" )
        {
            return std::nullopt;
        }

        throw py::value_error( "context_length must be a number of tokens or 'auto', not '" + *text + "'." );
    }

    const int64_t length = std::get<int64_t>( argument );

    if ( length <= 0 )
    {
        throw py::value_error(
            "context_length must be greater than zero, or 'auto', not " + std::to_string( length ) + "." );
    }

    return length;
}

/**
 * @brief Model text as a Python string, decoded from UTF-8 under a Python error handler.
 *
 * Ids cut off inside a multi-byte character are ordinary output -- a reply stopped at max_tokens.
 * "strict" raises UnicodeDecodeError on them, which is how a streaming caller knows to wait for the
 * next token; "replace" gives U+FFFD, as HuggingFace's decode does for the same bytes.
 */
static py::str textFromBytes( const std::string& bytes, const std::string& errors )
{
    PyObject* text = PyUnicode_DecodeUTF8(
        bytes.data(), static_cast<Py_ssize_t>( bytes.size() ), errors.c_str() );

    if ( text == nullptr )
    {
        throw py::error_already_set();
    }

    return py::reinterpret_steal<py::str>( text );
}

using Mila::Bindings::GemmaConfigInfo;
using Mila::Bindings::GemmaSession;
using Mila::Bindings::GenerateResultInfo;
using Mila::Bindings::LlamaConfigInfo;
using Mila::Bindings::LlamaSession;
using Mila::Bindings::QwenConfigInfo;
using Mila::Bindings::Qwen4ConfigInfo;
using Mila::Bindings::QwenSession;
using Mila::Bindings::Qwen4Session;
using Mila::Bindings::Tokenizer;

// ============================================================================
// StopController — exposes std::stop_source to Python
// ============================================================================

/**
 * @brief Python-visible handle for cooperative generation cancellation.
 *
 * Construct one instance per request; pass to generate() and call
 * request_stop() on client disconnect. A single instance must not be shared
 * across concurrent requests.
 */
class StopController
{
public:
    void request_stop() { source_.request_stop(); }
    bool stop_requested() const { return source_.get_token().stop_requested(); }
    std::stop_token get_token() { return source_.get_token(); }

private:
    std::stop_source source_;
};

// ============================================================================
// BpeTokenizer bindings
// ============================================================================

static void bind_tokenizer( py::module_& m )
{
    py::class_<Tokenizer, std::shared_ptr<Tokenizer>>( m, "BpeTokenizer" )
        .def_static( "load_llama32",
            []( const std::string& path ) {
                return Tokenizer::loadLlama32( path );
            },
            py::arg( "path" ),
            "Load a Llama 3.2 tokenizer from a Mila binary vocabulary file." )
        .def_static( "load_gemma",
            []( const std::string& path ) {
                return Tokenizer::loadGemma( path );
            },
            py::arg( "path" ),
            "Load a Gemma 4 SentencePiece tokenizer from a Mila binary vocabulary file." )
        .def_static( "load_qwen",
            []( const std::string& path ) {
                return Tokenizer::loadQwen( path );
            },
            py::arg( "path" ),
            "Load a Qwen 3.8 tokenizer from a Mila binary vocabulary file." )
        .def_static( "load_qwen4",
            []( const std::string& path ) {
                return Tokenizer::loadQwen4( path );
            },
            py::arg( "path" ),
            "Load a Qwen 4 tokenizer from a Mila binary vocabulary file, the same file as Qwen 3.8's." )
        .def_static( "from_store",
            []( const std::string& name ) {
                return Tokenizer::fromStore( name );
            },
            py::arg( "name" ),
            "Load the tokenizer of an installed model, by store name.\n\n"
            "The record says which loader the weights need, so nothing pairs a\n"
            "tokenizer path with a weights path by hand.\n\n"
            "Raises RuntimeError if the model is not installed or its files are missing." )
        .def( "encode",
            []( Tokenizer& self, const std::string& text ) -> std::vector<int32_t> {
                py::gil_scoped_release _;
                return self.encode( text );
            },
            py::arg( "text" ),
            "Encode UTF-8 text to a list of token IDs. A model's control token spelled out in the text is that token." )
        .def( "encode",
            []( Tokenizer& self, const py::dict& prompt ) -> std::vector<int32_t> {
                if ( !prompt.contains( "text" ) || !prompt.contains( "segments" ) )
                {
                    throw py::value_error( "encode takes text, or a prompt as ChatProtocol.format_prompt returns it, "
                        "with its 'text' and 'segments'" );
                }

                const auto text = prompt[ "text" ].cast<std::string>();
                const auto segments = prompt[ "segments" ].cast<std::vector<std::tuple<std::size_t, bool, bool>>>();

                py::gil_scoped_release _;
                return self.encodeSegments( text, segments );
            },
            py::arg( "prompt" ),
            "Encode a prompt from ChatProtocol.format_prompt.\n\n"
            "Pass the whole prompt, not its 'text': a control token spelled out in a message, a page or a\n"
            "tool's result is then encoded as the characters it is written with, and cannot end the turn\n"
            "it stands in or begin another." )
        .def( "decode",
            []( Tokenizer& self, const std::vector<int32_t>& ids, const std::string& errors ) {
                std::string bytes;
                {
                    py::gil_scoped_release _;
                    bytes = self.decode( ids );
                }

                return textFromBytes( bytes, errors );
            },
            py::arg( "ids" ),
            py::arg( "errors" ) = "strict",
            "Decode a list of token IDs to text.\n\n"
            "errors is a Python error handler, as for bytes.decode(). Ids can stop inside\n"
            "a multi-byte character: 'strict' (the default) raises UnicodeDecodeError, so a\n"
            "stream can wait for the next token; 'replace' gives U+FFFD, as HuggingFace\n"
            "decodes a whole reply." )
        .def( "token_to_string",
            []( const Tokenizer& self, int32_t token_id ) {
                return self.tokenToString( token_id );
            },
            py::arg( "token_id" ) )
        .def( "is_valid_token",
            []( const Tokenizer& self, int32_t token_id ) {
                return self.isValidToken( token_id );
            },
            py::arg( "token_id" ) )
        .def_property_readonly( "vocab_size",
            []( const Tokenizer& self ) { return self.vocabSize(); } )
        .def_property_readonly( "bos_token_id",
            []( const Tokenizer& self ) -> py::object {
                auto id = self.bosTokenId();
                return id ? py::cast( *id ) : py::none();
            } )
        .def_property_readonly( "eos_token_id",
            []( const Tokenizer& self ) -> py::object {
                auto id = self.eosTokenId();
                return id ? py::cast( *id ) : py::none();
            } )
        .def_property_readonly( "pad_token_id",
            []( const Tokenizer& self ) -> py::object {
                auto id = self.padTokenId();
                return id ? py::cast( *id ) : py::none();
            } );
}

// ============================================================================
// Distribution bindings — the model store, and a hub driven from Python
// ============================================================================

/**
 * @brief The store's byte sink, presented to Python as a callable.
 *
 * A transport implemented in Python hands chunks here as they arrive. The bytes go straight
 * into the store's hash-and-write pass, so they are touched once: there is no staging file to
 * re-read and no second digest. The GIL is released around that pass, or a 6 GB transfer would
 * serialize against the interpreter.
 *
 * The buffer must not be mutated while the call is in flight. `bytes` -- what every Python HTTP
 * library yields -- is immutable, so this is only a caution for a caller passing a bytearray.
 */
class ChunkWriter
{
public:
    explicit ChunkWriter( const Mila::Bindings::ChunkSink& sink ) : sink_( sink ) {}

    bool write( py::buffer data ) const
    {
        const py::buffer_info info = data.request();

        const char* bytes = static_cast<const char*>( info.ptr );
        const std::size_t length =
            static_cast<std::size_t>( info.size ) * static_cast<std::size_t>( info.itemsize );

        py::gil_scoped_release release;

        return sink_( bytes, length );
    }

private:
    const Mila::Bindings::ChunkSink& sink_;
};

/**
 * @brief Wrap a Python callable as the library's HTTP fetch delegate.
 *
 * None means "use whatever transport this build has", which is an empty delegate rather than
 * one that fails -- the library decides, not this shim.
 */
static Mila::Bindings::HttpFetchDelegate makeHttpFetchDelegate( py::object transport )
{
    if ( transport.is_none() )
    {
        return {};
    }

    return [transport](
        const std::string& url,
        const std::vector<Mila::Bindings::HttpHeaderInfo>& headers,
        const Mila::Bindings::ChunkSink& sink ) -> Mila::Bindings::HttpResponseInfo
        {
            py::gil_scoped_acquire acquire;

            // Headers as a plain dict: order carries no meaning here and a mapping is what a
            // Python HTTP library wants.
            py::dict header_map;

            for ( const auto& header : headers )
            {
                header_map[ py::str( header.name ) ] = py::str( header.value );
            }

            // Scoped to this call: the writer borrows a sink valid only while the store is
            // inside ensureBlob. Reference policy so Python never takes ownership of
            // something with a shorter life than itself.
            ChunkWriter writer( sink );

            return transport(
                url, header_map,
                py::cast( &writer, py::return_value_policy::reference ) )
                .cast<Mila::Bindings::HttpResponseInfo>();
        };
}

static void bind_distribution( py::module_& m )
{
    py::class_<Mila::Bindings::HttpResponseInfo>( m, "HttpResponse" )
        .def( py::init<>() )
        .def( py::init( []( long http_code, std::string location, std::uint64_t content_length,
                bool transport_failed, std::string message ) {
                return Mila::Bindings::HttpResponseInfo{
                    http_code, std::move( location ), content_length,
                    transport_failed, std::move( message ) };
            } ),
            py::arg( "http_code" ) = 0,
            py::arg( "location" ) = std::string{},
            py::arg( "content_length" ) = 0,
            py::arg( "transport_failed" ) = false,
            py::arg( "message" ) = std::string{} )
        .def_readwrite( "http_code", &Mila::Bindings::HttpResponseInfo::http_code )
        .def_readwrite( "location", &Mila::Bindings::HttpResponseInfo::location,
            "The Location header verbatim. Do not follow it -- report it and stop." )
        .def_readwrite( "content_length", &Mila::Bindings::HttpResponseInfo::content_length )
        .def_readwrite( "transport_failed", &Mila::Bindings::HttpResponseInfo::transport_failed,
            "A connection, TLS or I/O failure, as distinct from any HTTP status." )
        .def_readwrite( "message", &Mila::Bindings::HttpResponseInfo::message );

    py::class_<ChunkWriter>( m, "ChunkWriter" )
        .def( "__call__", &ChunkWriter::write, py::arg( "data" ),
            "Hand one chunk to the store. Returns False to abort the transfer." );

    py::class_<Mila::Bindings::HubModelInfo>( m, "HubModel" )
        .def( py::init<>() )
        .def_readwrite( "owner", &Mila::Bindings::HubModelInfo::owner )
        .def_readwrite( "repository", &Mila::Bindings::HubModelInfo::repository )
        .def_readwrite( "gated", &Mila::Bindings::HubModelInfo::gated )
        .def_readwrite( "revision", &Mila::Bindings::HubModelInfo::revision )
        .def_readwrite( "last_modified", &Mila::Bindings::HubModelInfo::last_modified )
        .def_readwrite( "library", &Mila::Bindings::HubModelInfo::library )
        .def_readwrite( "tags", &Mila::Bindings::HubModelInfo::tags )
        .def_readwrite( "files", &Mila::Bindings::HubModelInfo::files );

    py::class_<Mila::Bindings::StoredModelInfo>( m, "StoredModel" )
        .def_readonly( "name", &Mila::Bindings::StoredModelInfo::name )
        .def_readonly( "architecture", &Mila::Bindings::StoredModelInfo::architecture )
        .def_readonly( "family", &Mila::Bindings::StoredModelInfo::family,
            "The session that loads it: 'gemma', 'llama', 'qwen' or 'qwen4'. Empty when this build loads none." )
        .def_readonly( "variant", &Mila::Bindings::StoredModelInfo::variant )
        .def_readonly( "weight_quantization",
            &Mila::Bindings::StoredModelInfo::weight_quantization )
        .def_readonly( "instruct", &Mila::Bindings::StoredModelInfo::instruct,
            "Instruction-tuned. Decides the prompt template a consumer applies." )
        .def_readonly( "capabilities_declared", &Mila::Bindings::StoredModelInfo::capabilities_declared,
            "False for a model published before models said what they can do: thinking, tools and agentic are then "
            "unknown, not no." )
        .def_readonly( "thinking", &Mila::Bindings::StoredModelInfo::thinking,
            "The model has a reasoning channel." )
        .def_readonly( "tools", &Mila::Bindings::StoredModelInfo::tools,
            "The model was trained to call tools." )
        .def_readonly( "agentic", &Mila::Bindings::StoredModelInfo::agentic,
            "Measured by Mila to keep finding facts, following instructions and calling tools "
            "correctly deep into a conversation." )
        .def_readonly( "mtp", &Mila::Bindings::StoredModelInfo::mtp,
            "The model carries a draft model that speeds up generation." )
        .def_readonly( "modalities", &Mila::Bindings::StoredModelInfo::modalities,
            "Inputs besides text the model accepts in this version of Mila." )
        .def_readonly( "base_model", &Mila::Bindings::StoredModelInfo::base_model )
        .def_readonly( "license", &Mila::Bindings::StoredModelInfo::license )
        .def_readonly( "hub", &Mila::Bindings::StoredModelInfo::hub,
            "Empty when the model was published from this machine." )
        .def_readonly( "owner", &Mila::Bindings::StoredModelInfo::owner )
        .def_readonly( "repository", &Mila::Bindings::StoredModelInfo::repository )
        .def_readonly( "revision", &Mila::Bindings::StoredModelInfo::revision )
        .def_readonly( "installed_at", &Mila::Bindings::StoredModelInfo::installed_at )
        .def_readonly( "weights_path", &Mila::Bindings::StoredModelInfo::weights_path )
        .def_readonly( "tokenizer_path", &Mila::Bindings::StoredModelInfo::tokenizer_path )
        .def_readonly( "complete", &Mila::Bindings::StoredModelInfo::complete )
        .def_readonly( "bytes_on_disk", &Mila::Bindings::StoredModelInfo::bytes_on_disk )
        .def( "__repr__",
            []( const Mila::Bindings::StoredModelInfo& self ) {
                return "<StoredModel " + self.name + " (" + self.architecture + ")>";
            } );

    py::class_<Mila::Bindings::StoreUsageInfo>( m, "StoreUsage" )
        .def_readonly( "blob_bytes", &Mila::Bindings::StoreUsageInfo::blob_bytes )
        .def_readonly( "reclaimable_bytes", &Mila::Bindings::StoreUsageInfo::reclaimable_bytes )
        .def_readonly( "partial_bytes", &Mila::Bindings::StoreUsageInfo::partial_bytes )
        .def_readonly( "model_count", &Mila::Bindings::StoreUsageInfo::model_count )
        .def_readonly( "blob_count", &Mila::Bindings::StoreUsageInfo::blob_count );

    py::class_<Mila::Bindings::RemovalReportInfo>( m, "RemovalReport" )
        .def_readonly( "records_removed", &Mila::Bindings::RemovalReportInfo::records_removed )
        .def_readonly( "blobs_removed", &Mila::Bindings::RemovalReportInfo::blobs_removed )
        .def_readonly( "files_removed", &Mila::Bindings::RemovalReportInfo::files_removed )
        .def_readonly( "bytes_reclaimed", &Mila::Bindings::RemovalReportInfo::bytes_reclaimed )
        .def_readonly( "retained", &Mila::Bindings::RemovalReportInfo::retained,
            "Paths the platform refused to delete, most often a blob a live process maps." )
        .def_readonly( "unreadable_records", &Mila::Bindings::RemovalReportInfo::unreadable_records,
            "Record files that could not be read. While any exist, no model file is deleted." );

    py::class_<Mila::Bindings::ModelStoreHandle>( m, "ModelStore" )
        .def( py::init<const std::string&>(), py::arg( "root" ) = std::string{},
            "Open the local store. An empty root takes MILA_CACHE_DIR, then the Store folder in your "
            "Mila folder -- the same store Chat and the Mila Inference Server use." )
        .def_property_readonly( "root",
            []( const Mila::Bindings::ModelStoreHandle& self ) { return self.root(); } )
        .def( "list", &Mila::Bindings::ModelStoreHandle::list,
            "Every installed model, complete or not." )
        .def( "locate", &Mila::Bindings::ModelStoreHandle::locate, py::arg( "name" ),
            "The model under this name, or None when it is absent or a blob is missing." )
        .def( "remove", &Mila::Bindings::ModelStoreHandle::remove, py::arg( "name" ),
            "Remove a model and the files only it uses. Files another model uses stay." )
        .def( "usage", &Mila::Bindings::ModelStoreHandle::usage,
            "What the store holds and what could be reclaimed." )
        .def( "install",
            []( Mila::Bindings::ModelStoreHandle& self, const std::string& package_directory,
                const std::string& name, bool replace, bool move_files ) {
                py::gil_scoped_release _;

                return self.install( package_directory, name, replace, move_files );
            },
            py::arg( "package_directory" ),
            py::arg( "name" ) = std::string{},
            py::arg( "replace" ) = false,
            py::arg( "move_files" ) = true,
            "Install a package directory into the store. Every file is hashed as it is\n"
            "adopted, so a blob is trusted only after its digest matches the manifest." )
        .def( "pull",
            []( Mila::Bindings::ModelStoreHandle& self, const std::string& name,
                const std::string& owner, py::object transport ) {
                auto delegate = makeHttpFetchDelegate( transport );

                // Released for the whole pull; the delegate reacquires per request, and
                // ChunkWriter drops it again for each hash-and-write.
                py::gil_scoped_release release;

                return self.pull( name, owner, delegate );
            },
            py::arg( "name" ),
            py::arg( "owner" ),
            py::arg( "transport" ) = py::none(),
            "Pull a published model, fetching every file its manifest declares and writing\n"
            "the record last, so a failed pull leaves nothing that looks installed.\n\n"
            "The library builds the URLs, finds the token, sets any Range, parses the\n"
            "manifest and verifies every digest. transport only moves bytes:\n\n"
            "    transport(url, headers, writer) -> HttpResponse\n\n"
            "headers is a dict to send verbatim -- the token and any Range are already in\n"
            "it. Call writer(chunk) for each chunk of a 2xx body; those bytes are hashed and\n"
            "written in one pass, so nothing is staged and re-read, and a False return means\n"
            "stop. Pass None for mila.http_transport, the standard-library implementation\n"
            "the package ships.\n\n"
            "Two obligations. Do NOT follow redirects: report location verbatim and stop, or\n"
            "the token travels to whatever host the 302 names. And report the status without\n"
            "interpreting it -- a Range answered 200 rather than 206 is the library's call." )
        .def( "list_hub_models",
            []( const Mila::Bindings::ModelStoreHandle& self, const std::string& owner,
                py::object transport ) {
                auto delegate = makeHttpFetchDelegate( transport );

                py::gil_scoped_release release;

                return self.listHubModels( owner, delegate );
            },
            py::arg( "owner" ),
            py::arg( "transport" ) = py::none(),
            "Every repository the owner publishes that Mila can load. Same transport\n"
            "contract as pull(); the listing is parsed by the library." );

    m.def( "default_hub_owner", &Mila::Bindings::defaultHubOwner,
        "The hub owner Mila publishes under." );

    py::class_<Mila::Bindings::SamplingSettingsInfo>( m, "SamplingSettings" )
        .def_readonly( "temperature", &Mila::Bindings::SamplingSettingsInfo::temperature )
        .def_readonly( "top_k", &Mila::Bindings::SamplingSettingsInfo::top_k )
        .def_readonly( "top_p", &Mila::Bindings::SamplingSettingsInfo::top_p )
        .def_readonly( "presence_penalty", &Mila::Bindings::SamplingSettingsInfo::presence_penalty )
        .def( "__repr__", []( const Mila::Bindings::SamplingSettingsInfo& self ) {
            return std::format( "SamplingSettings(temperature={}, top_k={}, top_p={}, presence_penalty={})",
                self.temperature, self.top_k, self.top_p, self.presence_penalty );
        } );

    py::class_<GenerateResultInfo>( m, "GenerateResult", "What a model's generate() reports once the reply ends." )
        .def_readonly( "status", &GenerateResultInfo::status,
            "Why generation stopped: 'stop', 'length', 'context_limit' or 'cancelled'." )
        .def_readonly( "reused_prompt_tokens", &GenerateResultInfo::reused_prompt_tokens,
            "How many tokens at the start of the prompt the model still held from an\n"
            "earlier reply, and so did not read again. 0 when it read the whole prompt,\n"
            "which it always does when a seed is given." )
        .def( "__repr__", []( const GenerateResultInfo& self ) {
            return std::format( "GenerateResult(status='{}', reused_prompt_tokens={})", self.status, self.reused_prompt_tokens );
        } );

    m.def( "recommended_sampling", &Mila::Bindings::recommendedSampling, py::arg( "name" ), py::arg( "thinking" ),
        "The sampling an installed model's publisher recommends, with thinking on or off.\n\n"
        "What a session's generate() uses for every knob it is not given. A setting the\n"
        "publisher does not state is the sampler's neutral value: temperature 1.0, top_k 0,\n"
        "top_p 1.0, presence_penalty 0.0.\n\n"
        "Raises RuntimeError if no model of that name is installed." );

    m.def( "stored_weight_quantization", &Mila::Bindings::storedWeightQuantization, py::arg( "name" ),
        "The weight format an installed model is stored in: 'bf16', 'fp8', 'fp4', 'q4_0', 'q4_0-q8_0', 'cb2-3' or\n'fp4-cb3'.\n\n"
        "Raises RuntimeError if no model of that name is installed." );

    m.def( "fitting_weight_quantizations",
        []( const std::string& name, std::optional<int> device_index ) {
            py::gil_scoped_release _;

            return Mila::Bindings::fittingWeightQuantizations( name, device_index );
        },
        py::arg( "name" ),
        py::arg( "device_index" ) = py::none(),
        "The weight formats an installed model runs at on the device, as the planner\n"
        "answers it against the device's whole memory.\n"
        "device_index None (default) asks of every CUDA device.\n\n"
        "The stored format comes first when it fits. Unquantized weights also list\n"
        "'fp8' and 'fp4' when those fit, which quantize as the model loads. An empty list\n"
        "means nothing fits; None means the planner could not answer, as for a model\n"
        "whose files are missing.\n\n"
        "Raises RuntimeError if no model of that name is installed." );
}

// ============================================================================
// Runtime — the library this extension carries, and the devices it can run on
// ============================================================================

static void bind_runtime( py::module_& m )
{
    py::class_<Mila::Bindings::CudaDeviceInfo>( m, "CudaDevice" )
        .def_readonly( "index", &Mila::Bindings::CudaDeviceInfo::index,
            "The device_index that from_store() takes. Not the index nvidia-smi prints." )
        .def_readonly( "name", &Mila::Bindings::CudaDeviceInfo::name )
        .def_property_readonly( "compute_capability",
            []( const Mila::Bindings::CudaDeviceInfo& self ) {
                return py::make_tuple( self.compute_capability_major, self.compute_capability_minor );
            },
            "(major, minor), e.g. (8, 9)." )
        .def_readonly( "total_memory_bytes", &Mila::Bindings::CudaDeviceInfo::total_memory_bytes )
        .def_readonly( "pci_domain", &Mila::Bindings::CudaDeviceInfo::pci_domain )
        .def_readonly( "pci_bus", &Mila::Bindings::CudaDeviceInfo::pci_bus )
        .def_readonly( "pci_device", &Mila::Bindings::CudaDeviceInfo::pci_device )
        .def( "__repr__",
            []( const Mila::Bindings::CudaDeviceInfo& self ) {
                return "<CudaDevice " + std::to_string( self.index ) + ": " + self.name + ">";
            } );

    m.def( "cuda_devices", &Mila::Bindings::cudaDevices,
        "The CUDA devices Mila can run on, in device_index order.\n\n"
        "The index is CUDA's, which can differ from the one nvidia-smi prints; the PCI\n"
        "domain, bus and device identify the same card in both." );

    m.def( "version", &Mila::Bindings::version,
        "The version of the Mila library in this extension, e.g. '0.21.0-dev+54'.\n\n"
        "__version__ is the version pip installed. After a rebuild without a reinstall,\n"
        "the two differ, and version() is the one that ran." );
}

// ============================================================================
// LlamaModel bindings — Llama 3.2 3B Instruct, CUDA BF16
// ============================================================================

static void bind_llama_model( py::module_& m )
{
    py::class_<LlamaSession>( m, "LlamaModel" )
        .def_static( "load",
            []( const std::string& path,
                const ContextLengthArgument& context_length,
                std::optional<int> device_index,
                const std::string& quantization,
                const std::string& kv_cache,
                std::optional<int64_t> min_context_length ) -> std::unique_ptr<LlamaSession>
            {
                const std::optional<int64_t> length = parseContextLength( context_length );

                py::gil_scoped_release _;

                return LlamaSession::load(
                    path, length, min_context_length, device_index, quantization, kv_cache );
            },
            py::arg( "path" ),
            py::arg( "context_length" ) = "auto",
            py::arg( "device_index" ) = py::none(),
            py::arg( "quantization" ) = "bf16",
            py::arg( "kv_cache" ) = "auto",
            py::arg( "min_context_length" ) = py::none(),
            "Load Llama 3.x Instruct weights from an unquantized Mila weights file.\n\n"
            "Args:\n"
            "    path:           Path to a Mila weights file.\n"
            "    context_length: Tokens the model can hold, prompt and reply together,\n"
            "                    or 'auto' (default) for the longest that fits the GPU.\n"
            "    device_index:   A CUDA device index, or None (default) for every CUDA\n"
            "                    device: Mila chooses the one where the model gets the\n"
            "                    longest context.\n"
            "    kv_cache:       'bf16', 'fp8', which holds the context in half the memory, or\n"
            "                    'auto' (default): 'fp8' for a model that needs it to hold a long\n"
            "                    context on this GPU or runs faster with it, else 'bf16'. The\n"
            "                    kv_cache property reports the one chosen.\n"
            "    min_context_length: The shortest context 'auto' may choose; a model that cannot\n"
            "                    hold it does not load. None (default) is 16384. Not used when\n"
            "                    context_length is a number.\n"
            "    quantization:   'bf16', 'fp8', 'fp4' or 'q4_0', applied at load time\n"
            "                    (default: 'bf16'). FP4 and Q4_0 require SM >= 8.0 (RTX 30xx\n"
            "                    or newer); FP8 requires SM >= 8.9 (RTX 40xx or newer).\n\n"
            "Pre-quantized weights cannot be loaded here -- their bytes are already\n"
            "FP4 or FP8, and only the store record says which. Use from_store()." )
        .def_static( "from_store",
            []( const std::string& name,
                const ContextLengthArgument& context_length,
                std::optional<int> device_index,
                const std::string& kv_cache,
                std::optional<int64_t> min_context_length ) -> std::unique_ptr<LlamaSession>
            {
                const std::optional<int64_t> length = parseContextLength( context_length );

                py::gil_scoped_release _;

                return LlamaSession::fromStore( name, length, min_context_length, device_index, kv_cache );
            },
            py::arg( "name" ),
            py::arg( "context_length" ) = "auto",
            py::arg( "device_index" ) = py::none(),
            py::arg( "kv_cache" ) = "auto",
            py::arg( "min_context_length" ) = py::none(),
            "Load an installed Llama model by store name, as its weights already are.\n\n"
            "The record settles the quantization, so a published FP4 or FP8 model\n"
            "loads without the caller knowing what it is. Nothing is downloaded: an\n"
            "uninstalled name raises RuntimeError.\n\n"
            "Args:\n"
            "    name:           Store name, e.g. 'Llama-3.2-3B-Instruct-fp4'.\n"
            "    context_length: Tokens the model can hold, prompt and reply together,\n"
            "                    or 'auto' (default) for the longest that fits the GPU.\n"
            "                    The context_length property reports the one chosen.\n"
            "    device_index:   A CUDA device index, or None (default) for every CUDA\n"
            "                    device: Mila chooses the one where the model gets the\n"
            "                    longest context.\n"
            "    kv_cache:       'bf16', 'fp8', which holds the context in half the memory, or\n"
            "                    'auto' (default): 'fp8' for a model that needs it to hold a long\n"
            "                    context on this GPU or runs faster with it, else 'bf16'. The\n"
            "                    kv_cache property reports the one chosen.\n"
            "    min_context_length: The shortest context 'auto' may choose; a model that cannot\n"
            "                    hold it does not load. None (default) is 16384. Not used when\n"
            "                    context_length is a number.\n\n"
            "Raises RuntimeError if the model does not fit the GPU at that length, naming\n"
            "what it needs and what is free." )
        .def( "generate",
            []( LlamaSession& self,
                const std::vector<int32_t>& prompt_tokens,
                py::function on_token,
                std::size_t max_new_tokens,
                std::optional<float> temperature,
                std::optional<int> top_k,
                std::optional<float> top_p,
                StopController* stop_ctrl,
                std::optional<float> presence_penalty,
                std::optional<bool> thinking,
                std::optional<std::uint64_t> seed ) -> GenerateResultInfo
            {
                std::stop_token stop = stop_ctrl
                    ? stop_ctrl->get_token()
                    : std::stop_token{};

                py::gil_scoped_release release;

                return self.generate(
                    prompt_tokens,
                    [&on_token]( int32_t tok ) {
                        py::gil_scoped_acquire acquire;
                        on_token( tok );
                    },
                    max_new_tokens, temperature, top_k, top_p, presence_penalty, thinking, seed,
                    std::move( stop ) );
            },
            py::arg( "prompt_tokens" ),
            py::arg( "on_token" ),
            py::arg( "max_new_tokens" ) = 64,
            py::arg( "temperature" ) = py::none(),
            py::arg( "top_k" ) = py::none(),
            py::arg( "top_p" ) = py::none(),
            py::arg( "stop_controller" ) = py::none(),
            py::arg( "presence_penalty" ) = py::none(),
            py::arg( "thinking" ) = py::none(),
            py::arg( "seed" ) = py::none(),
            "Generate token by token. on_token(id: int) is called for each generated\n"
            "token (EOS excluded). Blocks until generation completes or\n"
            "stop_controller.request_stop() is called.\n\n"
            "Sampling: temperature, top_k, top_p and presence_penalty each default to the\n"
            "model's recommended setting for thinking -- whether the prompt was rendered\n"
            "with thinking on. thinking defaults to the chat template's own default.\n"
            "temperature=0.0 is greedy; top_k=0 and top_p=1.0 turn that filter off;\n"
            "presence_penalty is subtracted from each token the reply has already used.\n\n"
            "seed reseeds the sampler and prefills the whole prompt, so the same prompt,\n"
            "settings and seed give the same reply whatever ran before. Left out,\n"
            "sampling continues from the last reply and a prompt that repeats the last\n"
            "one's start skips prefilling it.\n\n"
            "Returns a GenerateResult. Its status is why generation stopped:\n"
            "    'stop'           the model finished on its own (EOS)\n"
            "    'length'         max_new_tokens was reached\n"
            "    'context_limit'  the context window was exhausted\n"
            "    'cancelled'      stop_controller.request_stop() was called\n"
            "Its reused_prompt_tokens is how much of the prompt was already read." )
        .def( "get_config",
            []( const LlamaSession& self ) {
                const LlamaConfigInfo cfg = self.getConfig();
                py::dict d;
                d["vocab_size"] = cfg.vocab_size;
                d["max_sequence_length"] = cfg.max_sequence_length;
                d["model_dim"] = cfg.model_dim;
                d["num_layers"] = cfg.num_layers;
                d["num_heads"] = cfg.num_heads;
                d["num_kv_heads"] = cfg.num_kv_heads;
                d["hidden_dim"] = cfg.hidden_dim;
                d["rope_theta"] = cfg.rope_theta;
                return d;
            } )
        .def_property_readonly( "context_length",
            []( const LlamaSession& self ) { return self.contextLength(); },
            "Tokens this model can hold, prompt and reply together: the number passed\n"
            "to the load, or the one 'auto' chose." )
        .def_property_readonly( "kv_cache",
            []( const LlamaSession& self ) { return self.kvCache(); },
            "How this model holds its context, 'bf16' or 'fp8': the one passed to the load,\n"
            "or the one 'auto' chose." )
        .def( "__repr__",
            []( const LlamaSession& self ) { return self.repr(); } );
}

// ============================================================================
// GemmaModel bindings — Gemma 4 12B, CUDA BF16
// ============================================================================

static void bind_gemma_model( py::module_& m )
{
    py::class_<GemmaSession>( m, "GemmaModel" )
        .def_static( "load",
            []( const std::string& path,
                const ContextLengthArgument& context_length,
                std::optional<int> device_index,
                const std::string& quantization,
                const std::string& kv_cache,
                std::optional<int64_t> min_context_length ) -> std::unique_ptr<GemmaSession>
            {
                const std::optional<int64_t> length = parseContextLength( context_length );

                py::gil_scoped_release _;

                return GemmaSession::load(
                    path, length, min_context_length, device_index, quantization, kv_cache );
            },
            py::arg( "path" ),
            py::arg( "context_length" ) = "auto",
            py::arg( "device_index" ) = py::none(),
            py::arg( "quantization" ) = "fp4",
            py::arg( "kv_cache" ) = "auto",
            py::arg( "min_context_length" ) = py::none(),
            "Load Gemma 4 weights from an unquantized Mila weights file.\n\n"
            "Args:\n"
            "    path:           Path to a Mila weights file.\n"
            "    context_length: Tokens the model can hold, prompt and reply together,\n"
            "                    or 'auto' (default) for the longest that fits the GPU.\n"
            "    device_index:   A CUDA device index, or None (default) for every CUDA\n"
            "                    device: Mila chooses the one where the model gets the\n"
            "                    longest context.\n"
            "    kv_cache:       'bf16', 'fp8', which holds the context in half the memory, or\n"
            "                    'auto' (default): 'fp8' for a model that needs it to hold a long\n"
            "                    context on this GPU or runs faster with it, else 'bf16'. The\n"
            "                    kv_cache property reports the one chosen.\n"
            "    min_context_length: The shortest context 'auto' may choose; a model that cannot\n"
            "                    hold it does not load. None (default) is 16384. Not used when\n"
            "                    context_length is a number.\n"
            "    quantization:   'bf16', 'fp8', 'fp4' or 'q4_0', applied at load time\n"
            "                    (default: 'fp4' -- a BF16 Gemma 4 12B needs ~24 GB\n"
            "                    and OOMs at load on the cards this targets).\n\n"
            "Pre-quantized weights cannot be loaded here. Use from_store()." )
        .def_static( "from_store",
            []( const std::string& name,
                const ContextLengthArgument& context_length,
                std::optional<int> device_index,
                const std::string& kv_cache,
                bool draft_model,
                std::optional<int64_t> min_context_length ) -> std::unique_ptr<GemmaSession>
            {
                const std::optional<int64_t> length = parseContextLength( context_length );

                py::gil_scoped_release _;

                return GemmaSession::fromStore( name, length, min_context_length, device_index, kv_cache, draft_model );
            },
            py::arg( "name" ),
            py::arg( "context_length" ) = "auto",
            py::arg( "device_index" ) = py::none(),
            py::arg( "kv_cache" ) = "auto",
            py::arg( "draft_model" ) = true,
            py::arg( "min_context_length" ) = py::none(),
            "Load an installed Gemma model by store name, as its weights already are.\n\n"
            "Args:\n"
            "    name:           Store name, e.g. 'gemma-4-12b-it-fp4'.\n"
            "    context_length: Tokens the model can hold, prompt and reply together,\n"
            "                    or 'auto' (default) for the longest that fits the GPU.\n"
            "                    The context_length property reports the one chosen.\n"
            "    device_index:   A CUDA device index, or None (default) for every CUDA\n"
            "                    device: Mila chooses the one where the model gets the\n"
            "                    longest context.\n"
            "    kv_cache:       'bf16', 'fp8', which holds the context in half the memory, or\n"
            "                    'auto' (default): 'fp8' for a model that needs it to hold a long\n"
            "                    context on this GPU or runs faster with it, else 'bf16'. The\n"
            "                    kv_cache property reports the one chosen.\n"
            "    min_context_length: The shortest context 'auto' may choose; a model that cannot\n"
            "                    hold it does not load. None (default) is 16384. Not used when\n"
            "                    context_length is a number.\n"
            "    draft_model:    True (default) uses the small draft model some models come\n"
            "                    with, which makes replies faster, where it fits beside the\n"
            "                    model without shortening the context. False leaves it out.\n\n"
            "Raises RuntimeError if the model does not fit the GPU at that length, naming\n"
            "what it needs and what is free." )
        .def( "generate",
            []( GemmaSession& self,
                const std::vector<int32_t>& prompt_tokens,
                py::function on_token,
                std::size_t max_new_tokens,
                std::optional<float> temperature,
                std::optional<int> top_k,
                std::optional<float> top_p,
                StopController* stop_ctrl,
                std::optional<float> presence_penalty,
                std::optional<bool> thinking,
                std::optional<std::uint64_t> seed ) -> GenerateResultInfo
            {
                std::stop_token stop = stop_ctrl
                    ? stop_ctrl->get_token()
                    : std::stop_token{};

                py::gil_scoped_release release;

                return self.generate(
                    prompt_tokens,
                    [&on_token]( int32_t tok ) {
                        py::gil_scoped_acquire acquire;
                        on_token( tok );
                    },
                    max_new_tokens, temperature, top_k, top_p, presence_penalty, thinking, seed,
                    std::move( stop ) );
            },
            py::arg( "prompt_tokens" ),
            py::arg( "on_token" ),
            py::arg( "max_new_tokens" ) = 64,
            py::arg( "temperature" ) = py::none(),
            py::arg( "top_k" ) = py::none(),
            py::arg( "top_p" ) = py::none(),
            py::arg( "stop_controller" ) = py::none(),
            py::arg( "presence_penalty" ) = py::none(),
            py::arg( "thinking" ) = py::none(),
            py::arg( "seed" ) = py::none(),
            "Generate token by token. on_token(id: int) is called for each generated\n"
            "token (EOS excluded). For HF token-for-token parity use temperature=0.0\n"
            "(greedy argmax).\n\n"
            "Sampling: temperature, top_k, top_p and presence_penalty each default to the\n"
            "model's recommended setting for thinking -- whether the prompt was rendered\n"
            "with thinking on. thinking defaults to the chat template's own default.\n"
            "temperature=0.0 is greedy; top_k=0 and top_p=1.0 turn that filter off;\n"
            "presence_penalty is subtracted from each token the reply has already used.\n\n"
            "seed reseeds the sampler and prefills the whole prompt, so the same prompt,\n"
            "settings and seed give the same reply whatever ran before. Left out,\n"
            "sampling continues from the last reply and a prompt that repeats the last\n"
            "one's start skips prefilling it.\n\n"
            "Returns a GenerateResult. Its status is why generation stopped:\n"
            "    'stop'           the model finished on its own (EOS)\n"
            "    'length'         max_new_tokens was reached\n"
            "    'context_limit'  the context window was exhausted\n"
            "    'cancelled'      stop_controller.request_stop() was called\n"
            "Its reused_prompt_tokens is how much of the prompt was already read." )
        .def( "get_config",
            []( const GemmaSession& self ) {
                const GemmaConfigInfo cfg = self.getConfig();
                py::dict d;
                d["vocab_size"] = cfg.vocab_size;
                d["max_sequence_length"] = cfg.max_sequence_length;
                d["model_dim"] = cfg.model_dim;
                d["num_layers"] = cfg.num_layers;
                d["num_heads"] = cfg.num_heads;
                d["num_kv_heads"] = cfg.num_kv_heads;
                d["head_dim"] = cfg.head_dim;
                d["global_head_dim"] = cfg.global_head_dim;
                d["hidden_dim"] = cfg.hidden_dim;
                d["window"] = cfg.window;
                d["rope_theta_local"] = cfg.rope_theta_local;
                d["rope_theta_global"] = cfg.rope_theta_global;
                d["final_logit_softcapping"] = cfg.final_logit_softcapping;
                return d;
            } )
        .def_property_readonly( "context_length",
            []( const GemmaSession& self ) { return self.contextLength(); },
            "Tokens this model can hold, prompt and reply together: the number passed\n"
            "to the load, or the one 'auto' chose." )
        .def_property_readonly( "kv_cache",
            []( const GemmaSession& self ) { return self.kvCache(); },
            "How this model holds its context, 'bf16' or 'fp8': the one passed to the load,\n"
            "or the one 'auto' chose." )
        .def( "__repr__",
            []( const GemmaSession& self ) { return self.repr(); } );
}

// ============================================================================
// QwenModel bindings — Qwen 3.8 27B, CUDA BF16
// ============================================================================

static void bind_qwen_model( py::module_& m )
{
    py::class_<QwenSession>( m, "QwenModel" )
        .def_static( "load",
            []( const std::string& path,
                const ContextLengthArgument& context_length,
                std::optional<int> device_index,
                const std::string& quantization,
                const std::string& kv_cache,
                std::optional<int64_t> min_context_length ) -> std::unique_ptr<QwenSession>
            {
                const std::optional<int64_t> length = parseContextLength( context_length );

                py::gil_scoped_release _;

                return QwenSession::load(
                    path, length, min_context_length, device_index, quantization, kv_cache );
            },
            py::arg( "path" ),
            py::arg( "context_length" ) = "auto",
            py::arg( "device_index" ) = py::none(),
            py::arg( "quantization" ) = "fp4",
            py::arg( "kv_cache" ) = "auto",
            py::arg( "min_context_length" ) = py::none(),
            "Load Qwen 3.8 weights from a Mila weights file.\n\n"
            "Args:\n"
            "    path:           Path to a Mila weights file.\n"
            "    context_length: Tokens the model can hold, prompt and reply together,\n"
            "                    or 'auto' (default) for the longest that fits the GPU.\n"
            "    device_index:   A CUDA device index, or None (default) for every CUDA\n"
            "                    device: Mila chooses the one where the model gets the\n"
            "                    longest context.\n"
            "    kv_cache:       'bf16', 'fp8', which holds the context in half the memory, or\n"
            "                    'auto' (default): 'fp8' for a model that needs it to hold a long\n"
            "                    context on this GPU or runs faster with it, else 'bf16'. The\n"
            "                    kv_cache property reports the one chosen.\n"
            "    min_context_length: The shortest context 'auto' may choose; a model that cannot\n"
            "                    hold it does not load. None (default) is 16384. Not used when\n"
            "                    context_length is a number.\n"
            "    quantization:   'bf16', 'fp8', 'fp4', 'cb2-3' or 'fp4-cb3'\n"
            "                    (default: 'fp4' -- a BF16 27B fits no card this\n"
            "                    targets). 'cb2-3' and 'fp4-cb3' name plans fitted\n"
            "                    offline, so they select packed weights' format\n"
            "                    rather than quantizing anything on the way in.\n\n"
            "Prefer from_store(), which reads what the weights already are." )
        .def_static( "from_store",
            []( const std::string& name,
                const ContextLengthArgument& context_length,
                std::optional<int> device_index,
                const std::string& kv_cache,
                std::optional<int64_t> min_context_length ) -> std::unique_ptr<QwenSession>
            {
                const std::optional<int64_t> length = parseContextLength( context_length );

                py::gil_scoped_release _;

                return QwenSession::fromStore( name, length, min_context_length, device_index, kv_cache );
            },
            py::arg( "name" ),
            py::arg( "context_length" ) = "auto",
            py::arg( "device_index" ) = py::none(),
            py::arg( "kv_cache" ) = "auto",
            py::arg( "min_context_length" ) = py::none(),
            "Load an installed Qwen model by store name, as its weights already are.\n\n"
            "Args:\n"
            "    name:           Store name, e.g. 'Qwen3.8-27B-fp4'.\n"
            "    context_length: Tokens the model can hold, prompt and reply together,\n"
            "                    or 'auto' (default) for the longest that fits the GPU.\n"
            "                    The context_length property reports the one chosen.\n"
            "    device_index:   A CUDA device index, or None (default) for every CUDA\n"
            "                    device: Mila chooses the one where the model gets the\n"
            "                    longest context.\n"
            "    kv_cache:       'bf16', 'fp8', which holds the context in half the memory, or\n"
            "                    'auto' (default): 'fp8' for a model that needs it to hold a long\n"
            "                    context on this GPU or runs faster with it, else 'bf16'. The\n"
            "                    kv_cache property reports the one chosen.\n"
            "    min_context_length: The shortest context 'auto' may choose; a model that cannot\n"
            "                    hold it does not load. None (default) is 16384. Not used when\n"
            "                    context_length is a number.\n\n"
            "Raises RuntimeError if the model does not fit the GPU at that length, naming\n"
            "what it needs and what is free." )
        .def( "generate",
            []( QwenSession& self,
                const std::vector<int32_t>& prompt_tokens,
                py::function on_token,
                std::size_t max_new_tokens,
                std::optional<float> temperature,
                std::optional<int> top_k,
                std::optional<float> top_p,
                StopController* stop_ctrl,
                std::optional<float> presence_penalty,
                std::optional<bool> thinking,
                std::optional<std::uint64_t> seed ) -> GenerateResultInfo
            {
                std::stop_token stop = stop_ctrl
                    ? stop_ctrl->get_token()
                    : std::stop_token{};

                py::gil_scoped_release release;

                return self.generate(
                    prompt_tokens,
                    [&on_token]( int32_t tok ) {
                        py::gil_scoped_acquire acquire;
                        on_token( tok );
                    },
                    max_new_tokens, temperature, top_k, top_p, presence_penalty, thinking, seed,
                    std::move( stop ) );
            },
            py::arg( "prompt_tokens" ),
            py::arg( "on_token" ),
            py::arg( "max_new_tokens" ) = 64,
            py::arg( "temperature" ) = py::none(),
            py::arg( "top_k" ) = py::none(),
            py::arg( "top_p" ) = py::none(),
            py::arg( "stop_controller" ) = py::none(),
            py::arg( "presence_penalty" ) = py::none(),
            py::arg( "thinking" ) = py::none(),
            py::arg( "seed" ) = py::none(),
            "Generate token by token. on_token(id: int) is called for each generated\n"
            "token (EOS excluded).\n\n"
            "Sampling: temperature, top_k, top_p and presence_penalty each default to the\n"
            "model's recommended setting for thinking -- whether the prompt was rendered\n"
            "with thinking on. thinking defaults to the chat template's own default.\n"
            "temperature=0.0 is greedy; top_k=0 and top_p=1.0 turn that filter off;\n"
            "presence_penalty is subtracted from each token the reply has already used.\n\n"
            "seed reseeds the sampler and prefills the whole prompt, so the same prompt,\n"
            "settings and seed give the same reply whatever ran before. Left out,\n"
            "sampling continues from the last reply and a prompt that repeats the last\n"
            "one's start skips prefilling it.\n\n"
            "Returns a GenerateResult. Its status is why generation stopped:\n"
            "    'stop'           the model finished on its own (EOS)\n"
            "    'length'         max_new_tokens was reached\n"
            "    'context_limit'  the context window was exhausted\n"
            "    'cancelled'      stop_controller.request_stop() was called\n"
            "Its reused_prompt_tokens is how much of the prompt was already read." )
        .def( "get_config",
            []( const QwenSession& self ) {
                const QwenConfigInfo cfg = self.getConfig();
                py::dict d;
                d["vocab_size"] = cfg.vocab_size;
                d["max_sequence_length"] = cfg.max_sequence_length;
                d["model_dim"] = cfg.model_dim;
                d["num_layers"] = cfg.num_layers;
                d["num_heads"] = cfg.num_heads;
                d["num_kv_heads"] = cfg.num_kv_heads;
                d["head_dim"] = cfg.head_dim;
                d["hidden_dim"] = cfg.hidden_dim;
                d["rope_theta"] = cfg.rope_theta;
                d["partial_rotary_factor"] = cfg.partial_rotary_factor;
                d["attention_output_gate"] = cfg.attention_output_gate;
                d["full_attention_interval"] = cfg.full_attention_interval;
                d["linear_num_key_heads"] = cfg.linear_num_key_heads;
                d["linear_num_value_heads"] = cfg.linear_num_value_heads;
                d["linear_head_dim"] = cfg.linear_head_dim;
                d["linear_conv_kernel_dim"] = cfg.linear_conv_kernel_dim;
                return d;
            } )
        .def_property_readonly( "context_length",
            []( const QwenSession& self ) { return self.contextLength(); },
            "Tokens this model can hold, prompt and reply together: the number passed\n"
            "to the load, or the one 'auto' chose." )
        .def_property_readonly( "kv_cache",
            []( const QwenSession& self ) { return self.kvCache(); },
            "How this model holds its context, 'bf16' or 'fp8': the one passed to the load,\n"
            "or the one 'auto' chose." )
        .def( "__repr__",
            []( const QwenSession& self ) { return self.repr(); } );
}

// ============================================================================
// Qwen4Model bindings — Qwen 4 35B-A3B, CUDA BF16
// ============================================================================

static void bind_qwen4_model( py::module_& m )
{
    py::class_<Qwen4Session>( m, "Qwen4Model" )
        .def_static( "load",
            []( const std::string& path,
                const ContextLengthArgument& context_length,
                std::optional<int> device_index,
                const std::string& quantization,
                const std::string& kv_cache,
                std::optional<int64_t> min_context_length ) -> std::unique_ptr<Qwen4Session>
            {
                const std::optional<int64_t> length = parseContextLength( context_length );

                py::gil_scoped_release _;

                return Qwen4Session::load(
                    path, length, min_context_length, device_index, quantization, kv_cache );
            },
            py::arg( "path" ),
            py::arg( "context_length" ) = "auto",
            py::arg( "device_index" ) = py::none(),
            py::arg( "quantization" ) = "q4_0-q8_0",
            py::arg( "kv_cache" ) = "auto",
            py::arg( "min_context_length" ) = py::none(),
            "Load Qwen 4 weights from a Mila weights file, with the package's n-gram table\n"
            "and expert ranking beside it.\n\n"
            "Args:\n"
            "    path:           Path to a Mila weights file.\n"
            "    context_length: Tokens the model can hold, prompt and reply together,\n"
            "                    or 'auto' (default) for the longest that fits the GPU.\n"
            "    device_index:   A CUDA device index, or None (default) for every CUDA\n"
            "                    device: Mila chooses the one where the model gets the\n"
            "                    longest context.\n"
            "    kv_cache:       'bf16', 'fp8', which holds the context in half the memory, or\n"
            "                    'auto' (default): 'fp8' for a model that needs it to hold a long\n"
            "                    context on this GPU or runs faster with it, else 'bf16'. The\n"
            "                    kv_cache property reports the one chosen.\n"
            "    min_context_length: The shortest context 'auto' may choose; a model that cannot\n"
            "                    hold it does not load. None (default) is 16384. Not used when\n"
            "                    context_length is a number.\n"
            "    quantization:   'q4_0-q8_0' (default), 'q4_0' or 'bf16'. The second holds the\n"
            "                    layers around the experts at BF16, in more memory; a file stored\n"
            "                    as 'q4_0-q8_0' loads only as that.\n\n"
            "Prefer from_store(), which reads what the weights already are." )
        .def_static( "from_store",
            []( const std::string& name,
                const ContextLengthArgument& context_length,
                std::optional<int> device_index,
                const std::string& kv_cache,
                bool draft_model,
                std::optional<int64_t> min_context_length ) -> std::unique_ptr<Qwen4Session>
            {
                const std::optional<int64_t> length = parseContextLength( context_length );

                py::gil_scoped_release _;

                return Qwen4Session::fromStore( name, length, min_context_length, device_index, kv_cache, draft_model );
            },
            py::arg( "name" ),
            py::arg( "context_length" ) = "auto",
            py::arg( "device_index" ) = py::none(),
            py::arg( "kv_cache" ) = "auto",
            py::arg( "draft_model" ) = true,
            py::arg( "min_context_length" ) = py::none(),
            "Load an installed Qwen 4 model by store name, as its weights already are.\n\n"
            "Args:\n"
            "    name:           Store name, e.g. 'qwen4-35b-a3b-q4_0-q8_0'.\n"
            "    context_length: Tokens the model can hold, prompt and reply together,\n"
            "                    or 'auto' (default) for the longest that fits the GPU.\n"
            "                    The context_length property reports the one chosen.\n"
            "    device_index:   A CUDA device index, or None (default) for every CUDA\n"
            "                    device: Mila chooses the one where the model gets the\n"
            "                    longest context.\n"
            "    kv_cache:       'bf16', 'fp8', which holds the context in half the memory, or\n"
            "                    'auto' (default): 'fp8' for a model that needs it to hold a long\n"
            "                    context on this GPU or runs faster with it, else 'bf16'. The\n"
            "                    kv_cache property reports the one chosen.\n"
            "    min_context_length: The shortest context 'auto' may choose; a model that cannot\n"
            "                    hold it does not load. None (default) is 16384. Not used when\n"
            "                    context_length is a number.\n"
            "    draft_model:    True (default) uses the small draft model some models come\n"
            "                    with, which makes replies faster, where it fits beside the\n"
            "                    model without shortening the context. False leaves it out.\n\n"
            "Raises RuntimeError if the model does not fit the GPU at that length, naming\n"
            "what it needs and what is free." )
        .def( "generate",
            []( Qwen4Session& self,
                const std::vector<int32_t>& prompt_tokens,
                py::function on_token,
                std::size_t max_new_tokens,
                std::optional<float> temperature,
                std::optional<int> top_k,
                std::optional<float> top_p,
                StopController* stop_ctrl,
                std::optional<float> presence_penalty,
                std::optional<bool> thinking,
                std::optional<std::uint64_t> seed ) -> GenerateResultInfo
            {
                std::stop_token stop = stop_ctrl
                    ? stop_ctrl->get_token()
                    : std::stop_token{};

                py::gil_scoped_release release;

                return self.generate(
                    prompt_tokens,
                    [&on_token]( int32_t tok ) {
                        py::gil_scoped_acquire acquire;
                        on_token( tok );
                    },
                    max_new_tokens, temperature, top_k, top_p, presence_penalty, thinking, seed,
                    std::move( stop ) );
            },
            py::arg( "prompt_tokens" ),
            py::arg( "on_token" ),
            py::arg( "max_new_tokens" ) = 64,
            py::arg( "temperature" ) = py::none(),
            py::arg( "top_k" ) = py::none(),
            py::arg( "top_p" ) = py::none(),
            py::arg( "stop_controller" ) = py::none(),
            py::arg( "presence_penalty" ) = py::none(),
            py::arg( "thinking" ) = py::none(),
            py::arg( "seed" ) = py::none(),
            "Generate token by token. on_token(id: int) is called for each generated\n"
            "token (EOS excluded).\n\n"
            "Sampling: temperature, top_k, top_p and presence_penalty each default to the\n"
            "model's recommended setting for thinking -- whether the prompt was rendered\n"
            "with thinking on. thinking defaults to the chat template's own default.\n"
            "temperature=0.0 is greedy; top_k=0 and top_p=1.0 turn that filter off;\n"
            "presence_penalty is subtracted from each token the reply has already used.\n\n"
            "seed reseeds the sampler and prefills the whole prompt, so the same prompt,\n"
            "settings and seed give the same reply whatever ran before. Left out,\n"
            "sampling continues from the last reply and a prompt that repeats the last\n"
            "one's start skips prefilling it.\n\n"
            "Returns a GenerateResult. Its status is why generation stopped:\n"
            "    'stop'           the model finished on its own (EOS)\n"
            "    'length'         max_new_tokens was reached\n"
            "    'context_limit'  the context window was exhausted\n"
            "    'cancelled'      stop_controller.request_stop() was called\n"
            "Its reused_prompt_tokens is how much of the prompt was already read." )
        .def( "get_config",
            []( const Qwen4Session& self ) {
                const Qwen4ConfigInfo cfg = self.getConfig();
                py::dict d;
                d["vocab_size"] = cfg.vocab_size;
                d["max_sequence_length"] = cfg.max_sequence_length;
                d["model_dim"] = cfg.model_dim;
                d["num_layers"] = cfg.num_layers;
                d["num_heads"] = cfg.num_heads;
                d["num_kv_heads"] = cfg.num_kv_heads;
                d["head_dim"] = cfg.head_dim;
                d["rope_theta"] = cfg.rope_theta;
                d["partial_rotary_factor"] = cfg.partial_rotary_factor;
                d["full_attention_layers"] = cfg.full_attention_layers;
                d["linear_num_key_heads"] = cfg.linear_num_key_heads;
                d["linear_num_value_heads"] = cfg.linear_num_value_heads;
                d["linear_head_dim"] = cfg.linear_head_dim;
                d["linear_conv_kernel_dim"] = cfg.linear_conv_kernel_dim;
                d["num_experts"] = cfg.num_experts;
                d["experts_per_token"] = cfg.experts_per_token;
                d["expert_hidden_dim"] = cfg.expert_hidden_dim;
                d["shared_expert_hidden_dim"] = cfg.shared_expert_hidden_dim;
                return d;
            } )
        .def_property_readonly( "context_length",
            []( const Qwen4Session& self ) { return self.contextLength(); },
            "Tokens this model can hold, prompt and reply together: the number passed\n"
            "to the load, or the one 'auto' chose." )
        .def_property_readonly( "kv_cache",
            []( const Qwen4Session& self ) { return self.kvCache(); },
            "How this model holds its context, 'bf16' or 'fp8': the one passed to the load,\n"
            "or the one 'auto' chose." )
        .def_property_readonly( "experts_on_device",
            []( const Qwen4Session& self ) { return self.expertsOnDevice(); },
            "Experts of each layer held on the GPU, the rest being in the computer's memory;\n"
            "None when every one is on the GPU." )
        .def( "__repr__",
            []( const Qwen4Session& self ) { return self.repr(); } );
}

// ============================================================================
// Chat protocol bindings — the model's grammar, projected from the runtime
// ============================================================================

namespace
{
    /// One turn from a Python mapping. Dicts rather than a bound class: a host reaching this
    /// already holds its conversation as dicts, and a class would make it build a second shape.
    Mila::Bindings::TurnInfo turnFromDict( const py::handle& item )
    {
        const py::dict turn = py::reinterpret_borrow<py::dict>( item );

        Mila::Bindings::TurnInfo info;
        info.role = turn.contains( "role" ) ? turn[ "role" ].cast<std::string>() : "user";
        info.content = turn.contains( "content" ) ? turn[ "content" ].cast<std::string>() : "";

        if ( turn.contains( "tool_calls" ) && !turn[ "tool_calls" ].is_none() )
        {
            for ( const auto& entry : turn[ "tool_calls" ] )
            {
                const py::dict call = py::reinterpret_borrow<py::dict>( entry );

                // An "id" a host carries for its own correlation is ignored rather than
                // rejected: no template renders one, so it is not this call's business.
                info.tool_calls.push_back( {
                    call.contains( "name" ) ? call[ "name" ].cast<std::string>() : std::string{},
                    call.contains( "arguments" )
                        ? call[ "arguments" ].cast<std::string>() : std::string{ "{}" },
                } );
            }
        }

        return info;
    }

    std::vector<Mila::Bindings::TurnInfo> turnsFromList( const py::iterable& history )
    {
        std::vector<Mila::Bindings::TurnInfo> turns;

        for ( const auto& item : history )
        {
            turns.push_back( turnFromDict( item ) );
        }

        return turns;
    }
}

static void bind_chat_protocol( py::module_& m )
{
    m.def( "qwen_format_prompt",
        []( const py::iterable& history,
            bool enable_thinking,
            int reasoning_effort,
            const std::string& tools_json ) {
            return Mila::Bindings::qwenFormatPrompt(
                turnsFromList( history ), enable_thinking, reasoning_effort, tools_json );
        },
        py::arg( "history" ),
        py::arg( "enable_thinking" ) = false,
        py::arg( "reasoning_effort" ) = 3,
        py::arg( "tools_json" ) = "",
        "Render a Qwen 3.8 conversation into the prompt its checkpoint was trained on.\n\n"
        "Args:\n"
        "    history:          Sequence of {'role', 'content', 'tool_calls'} mappings.\n"
        "                      Role is 'system', 'user', 'assistant' or 'tool'; a tool\n"
        "                      turn carries the result as its content. tool_calls is\n"
        "                      optional and holds {'id', 'name', 'arguments'} mappings\n"
        "                      whose arguments is a JSON object as text.\n"
        "    enable_thinking:  True leaves the reasoning span OPEN, so the response\n"
        "                      begins inside it and carries a close with no open.\n"
        "    reasoning_effort: 1..5, mapped onto the three levels the checkpoint knows.\n"
        "                      The middle level deliberately emits no instruction.\n"
        "    tools_json:       JSON array of tool signature objects, or '' for none.\n\n"
        "The template lives in the runtime, so this is the same prompt the chat harness\n"
        "builds. Raises RuntimeError for an unknown role, an empty history, or a history\n"
        "ending on an assistant turn." );

    m.def( "qwen_parse_tool_call",
            []( const std::string& response ) -> py::object {
                const auto call = Mila::Bindings::qwenParseToolCall( response );

                if ( !call.has_value() )
                {
                    return py::none();
                }

                py::dict parsed;
                parsed[ "name" ] = call->name;
                parsed[ "arguments" ] = call->arguments;

                return parsed;
            },
            py::arg( "response" ),
            "The first tool call in a Qwen response as {'name', 'arguments'}, or None.\n\n"
            "No id: Qwen pairs a call to its result positionally and its template never\n"
            "renders one, so a caller that needs a correlation id mints its own.\n\n"
            "Anchored on the <tool_call> span, so prose is never routed here and reasoning\n"
            "before a call is preserved. Raises RuntimeError when the span holds something\n"
            "that is not a call -- the model failing at its own protocol." );

    m.def( "qwen_protocol_tokens",
            []() {
                const auto tokens = Mila::Bindings::qwenProtocolTokens();

                py::dict d;
                d[ "turn_open" ] = tokens.turn_open;
                d[ "turn_close" ] = tokens.turn_close;
                d[ "reasoning_open" ] = tokens.reasoning_open;
                d[ "reasoning_close" ] = tokens.reasoning_close;
                d[ "tool_call_open" ] = tokens.tool_call_open;
                d[ "tool_call_close" ] = tokens.tool_call_close;
                d[ "tool_response_open" ] = tokens.tool_response_open;
                d[ "tool_response_close" ] = tokens.tool_response_close;

                return d;
            },
            "Qwen's control tokens, as the checkpoint vocabulary registers them.\n\n"
            "A streaming host needs these: generation stops at tool_call_close, or the\n"
            "model fabricates the tool result itself." );

    m.def( "gemma_format_prompt",
        []( const py::iterable& history,
            const std::string& tool_declarations,
            bool continue_open ) {
            return Mila::Bindings::gemmaFormatPrompt(
                turnsFromList( history ), tool_declarations, continue_open );
        },
        py::arg( "history" ),
        py::arg( "tool_declarations" ) = "",
        py::arg( "continue_open" ) = false,
        "Render a Gemma 4 conversation into the prompt its checkpoint was trained on.\n\n"
        "Args:\n"
        "    history:           Sequence of {'role', 'content', 'tool_calls'} mappings.\n"
        "                       Role is 'system', 'user', 'assistant' or 'tool'. The\n"
        "                       assistant is spelled 'model' in the prompt and a tool\n"
        "                       result renders as a user turn, both handled here. A tool\n"
        "                       turn carries its result ALREADY rendered by\n"
        "                       gemma_format_tool_response, which needs the tool's name.\n"
        "    tool_declarations: What gemma_tool_declarations() returns, or '' for none.\n"
        "    continue_open:     Emit the final turn open, with no closing marker and no\n"
        "                       thought prime, so the next token continues it. That is\n"
        "                       the shape after a tool response.\n\n"
        "The template lives in the runtime, so this is the same prompt the chat harness\n"
        "builds. Raises RuntimeError for an unknown role, or continue_open on an empty\n"
        "history." );

    m.def( "gemma_tool_declarations",
        &Mila::Bindings::gemmaToolDeclarations,
        py::arg( "tools_json" ),
        "Tool schemas in Gemma's trained <|tool>declaration:...<tool|> grammar.\n\n"
        "Takes a JSON array of tool schemas -- OpenAI function envelopes or bare\n"
        "declarations. Returns '' when none are usable, which is what tells the model\n"
        "there are none. Choosing WHICH tools to advertise is the caller's: a harness\n"
        "with UI-only tools filters them out first." );

    m.def( "gemma_parse_tool_call",
        []( const std::string& response ) -> py::object {
            const auto call = Mila::Bindings::gemmaParseToolCall( response );

            if ( !call.has_value() )
            {
                return py::none();
            }

            py::dict parsed;
            parsed[ "name" ] = call->name;
            parsed[ "arguments" ] = call->arguments;

            return parsed;
        },
        py::arg( "response" ),
        "The most recent tool call in a Gemma response as {'name', 'arguments'}, or None.\n\n"
        "No id: Gemma's grammar has no slot for one, so a caller that needs a correlation\n"
        "id mints its own. Namespaced targets are reduced to the bare handler name, and\n"
        "stray registered tokens are scrubbed from the name and from every string value." );

    m.def( "gemma_format_tool_call",
        &Mila::Bindings::gemmaFormatToolCall,
        py::arg( "name" ), py::arg( "arguments" ),
        "One assistant tool call rendered back into the native call grammar, for replay\n"
        "into a prompt. Arguments is a JSON object as text." );

    m.def( "gemma_format_tool_response",
        &Mila::Bindings::gemmaFormatToolResponse,
        py::arg( "name" ), py::arg( "result" ),
        "A client-executed tool result in Gemma's <|tool_response> grammar.\n\n"
        "The model reads the whole text, as the model's own template gives it: a result that\n"
        "is JSON is written as that JSON." );

    m.def( "gemma_extract_answer",
        &Mila::Bindings::gemmaExtractAnswer,
        py::arg( "text" ),
        "A channel-structured Gemma response reduced to the user-facing answer.\n\n"
        "Drops every tool-call/response span and every reasoning-channel span, then\n"
        "strips residual control tokens. Channels are removed wherever they appear, not\n"
        "just at the start: the 12B emits mid-answer thought channels on the agentic path." );

    m.def( "gemma_strip_control_tokens",
        &Mila::Bindings::gemmaStripControlTokens,
        py::arg( "text" ),
        "Every registered control token removed from decoded text, including the\n"
        "pipe-bracketed ones the enumerated set does not name." );

    m.def( "gemma_protocol_tokens",
        []() {
            const auto tokens = Mila::Bindings::gemmaProtocolTokens();

            py::dict d;
            d[ "turn_open" ] = tokens.turn_open;
            d[ "turn_close" ] = tokens.turn_close;
            d[ "reasoning_open" ] = tokens.reasoning_open;
            d[ "reasoning_close" ] = tokens.reasoning_close;
            d[ "tool_call_open" ] = tokens.tool_call_open;
            d[ "tool_call_close" ] = tokens.tool_call_close;
            d[ "tool_response_open" ] = tokens.tool_response_open;
            d[ "tool_response_close" ] = tokens.tool_response_close;

            return d;
        },
        "Gemma's control tokens, as the checkpoint vocabulary registers them.\n\n"
        "reasoning_open/close are the channel markers. A streaming host needs these:\n"
        "generation stops at tool_call_close, or the model fabricates the result itself." );
}

// ============================================================================
// ChatProtocol binding
// ============================================================================

static void bind_chat_protocol_object( py::module_& m )
{
    using Mila::Bindings::ChatProtocolHandle;

    const auto json = []() { return py::module_::import( "json" ); };

    py::class_<ChatProtocolHandle>( m, "ChatProtocol",
        "A model's chat template: turns a conversation into the prompt the model was published with, and\n"
        "its reply back into reasoning, text and tool calls.\n\n"
        "ChatProtocol.for_model(name) gives the one an installed model runs with. ChatProtocol.gemma(),\n"
        ".qwen(), .qwen4(), .llama31() and .llama32() give a template by name." )
        .def_static( "for_model", &ChatProtocolHandle::forInstalledModel, py::arg( "name" ),
            "The chat template an installed model runs with, read from its manifest.\n\n"
            "Raises ValueError for a model that is not installed, a base model, or one whose manifest\n"
            "does not say which template it uses -- a Llama model must say 3.1 or 3.2." )
        .def_static( "gemma", &ChatProtocolHandle::gemma, "Gemma 4's chat template." )
        .def_static( "qwen", &ChatProtocolHandle::qwen, "Qwen 3.8's chat template." )
        .def_static( "qwen4", &ChatProtocolHandle::qwen4, "Qwen 4's chat template." )
        .def_static( "llama31", &ChatProtocolHandle::llama31, "Llama 3.1's chat template." )
        .def_static( "llama32", &ChatProtocolHandle::llama32, "Llama 3.2's chat template." )
        .def( "format_prompt",
            [json]( const ChatProtocolHandle& self, const py::object& history,
                const std::map<std::string, std::string>& template_variables, const std::string& tools_json ) {
                const auto rendered = self.formatPrompt(
                    json().attr( "dumps" )( history ).cast<std::string>(), template_variables, tools_json );

                py::dict prompt;
                prompt[ "text" ] = rendered.text;
                prompt[ "segments" ] = rendered.segments;
                prompt[ "reply_begins_in_reasoning" ] = rendered.reply_begins_in_reasoning;

                return prompt;
            },
            py::arg( "history" ),
            py::arg( "template_variables" ) = std::map<std::string, std::string>{},
            py::arg( "tools_json" ) = "",
            "Render a conversation as the model's prompt, ready to generate from.\n\n"
            "Args:\n"
            "    history:            List of turns: {'role', 'content'}, where role is 'system', 'user',\n"
            "                        'assistant' or 'tool'. An assistant turn may carry 'tool_calls', a\n"
            "                        list of {'name', 'arguments'} with arguments a JSON object as text,\n"
            "                        and 'reasoning', its kept reasoning text. A tool turn carries the\n"
            "                        result as its content and 'tool_name', the tool that produced it.\n"
            "    template_variables: The template's own settings, by its own names -- see\n"
            "                        template_variables. Values are text: 'true', 'low'. Unset ones take\n"
            "                        the template's default.\n"
            "    tools_json:         JSON array of the tools offered, or '' for none.\n\n"
            "Returns {'text', 'segments', 'reply_begins_in_reasoning'}. Pass it whole to Tokenizer.encode and,\n"
            "with the reply, to parse_reply. 'segments' says which of the text is the template's own.\n"
            "Raises ValueError for a setting the template does not accept or a conversation it cannot\n"
            "render, naming what it accepts." )
        .def( "parse_reply",
            [json]( const ChatProtocolHandle& self, const std::string& text, const py::dict& prompt ) {
                const bool begins_in_reasoning = prompt.contains( "reply_begins_in_reasoning" )
                    && prompt[ "reply_begins_in_reasoning" ].cast<bool>();

                return json().attr( "loads" )( self.parseReply( text, begins_in_reasoning ) );
            },
            py::arg( "text" ), py::arg( "prompt" ),
            "Read a finished reply into {'reasoning', 'content', 'tool_calls', 'malformed_tool_calls'}.\n\n"
            "tool_calls lists every call the model made, in order, as {'name', 'arguments'}.\n"
            "malformed_tool_calls holds each call the model wrote that could not be read, as written:\n"
            "it is never dispatched, and never silently dropped." )
        .def( "format_tool_result",
            []( const ChatProtocolHandle& self, const std::string& name, const std::string& result ) {
                const auto rendered = self.formatToolResult( name, result );

                py::dict text;
                text[ "text" ] = rendered.text;
                text[ "segments" ] = rendered.segments;

                return text;
            },
            py::arg( "name" ), py::arg( "result" ),
            "One tool result as the template writes it, for appending to a turn already in progress.\n\n"
            "Returns {'text', 'segments'}, which Tokenizer.encode takes whole." )
        .def_property_readonly( "markers",
            [json]( const ChatProtocolHandle& self ) { return json().attr( "loads" )( self.markersJson() ); },
            "Where reasoning and calls begin and end in the model's output, and the text after which\n"
            "generation should stop." )
        .def_property_readonly( "template_variables",
            [json]( const ChatProtocolHandle& self ) { return json().attr( "loads" )( self.templateVariablesJson() ); },
            "The template's own settings: [{'name', 'values', 'default'}]. An empty 'values' takes any\n"
            "text; an empty 'default' is one the template works out when it renders, such as today's date." )
        .def_property_readonly( "renders_later_system_turns", &ChatProtocolHandle::rendersLaterSystemTurns,
            "Whether a system message after the first renders where it stands. When False, format_prompt\n"
            "refuses a history with one, and the text has to reach the model another way." );
}

// ============================================================================
// StopController binding
// ============================================================================

static void bind_stop_controller( py::module_& m )
{
    py::class_<StopController>( m, "StopController" )
        .def( py::init<>() )
        .def( "request_stop", &StopController::request_stop,
            "Signal the running generate() call to halt." )
        .def_property_readonly( "stop_requested", &StopController::stop_requested );
}

// ============================================================================
// Module entry point
// ============================================================================

// The extension is the PRIVATE half of the `mila` package: users import `mila`,
// whose __init__ registers the CUDA DLL directories and then re-exports from here.
// A bare top-level `mila` extension cannot do that -- there is no __init__ to run
// before the DLL load -- which is why the module is named _mila.
PYBIND11_MODULE( _mila, m )
{
    m.doc() =
        "Mila inference bindings for CUDA.\n\n"
        "Models:\n"
        "    GemmaModel  Gemma 4 Instruct, BF16 compute with FP4 weights.\n"
        "    LlamaModel  Llama 3.x Instruct, BF16 compute, optional FP8 or FP4 weights.\n"
        "    QwenModel   Qwen 3.8, BF16 compute, FP4 or a 2/3-bit codebook.\n"
        "    Qwen4Model  Qwen 4 mixture of experts, BF16 compute, Q4_0 weights.\n\n"
        "Load an installed model by name with from_store(), which reads the store record\n"
        "and so knows what the weights already are -- a published model is pre-quantized,\n"
        "and only its record says to what. load() remains for a loose weights\n"
        "file, where the quantization is the caller's choice. BpeTokenizer.from_store()\n"
        "takes the same name, so nothing pairs two paths by hand. Both loads choose the\n"
        "longest context the GPU can hold unless context_length fixes one. The GIL is released\n"
        "around generation, so streaming callbacks, a StopController and Ctrl-C all work\n"
        "from Python.\n\n"
        "Distribution:\n"
        "    ModelStore  The local store Chat and the Mila Inference Server share:\n"
        "                list, locate, remove, usage, install, pull.\n\n"
        "Pull and load are separate verbs and only the store is loadable. pull() takes the\n"
        "transport as an argument, so this build needs no HTTP client of its own.\n\n"
        "Runtime:\n"
        "    version()       The Mila library in this extension.\n"
        "    cuda_devices()  The CUDA devices it can run on, by the device_index loads take.";

    m.def( "initialize",
        []( const std::string& level ) {
            Mila::Bindings::initialize( level );
        },
        py::arg( "log_level" ) = "warning",
        "Print Mila's log on the console, from log_level up: trace | info | warning | error.\n"
        "Optional: without it Mila runs the same and logs nothing." );

    bind_runtime( m );
    bind_stop_controller( m );
    bind_chat_protocol( m );
    bind_chat_protocol_object( m );
    bind_distribution( m );
    bind_tokenizer( m );
    bind_llama_model( m );
    bind_gemma_model( m );
    bind_qwen_model( m );
    bind_qwen4_model( m );
}
