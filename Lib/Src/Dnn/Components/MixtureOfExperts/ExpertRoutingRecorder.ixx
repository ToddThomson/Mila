/**
 * @file ExpertRoutingRecorder.ixx
 * @brief Writes the experts each router picks, layer by layer and token by token, to a compact trace file.
 *
 * See Specifications/MixtureOfExperts.md 8.1 for the file format and how the trace is read.
 */

export module Dnn.Components.ExpertRoutingRecorder;

import std;
import Compute.Observation;

namespace Mila::Dnn
{
    using namespace Mila::Dnn::Compute;

    /**
     * @brief A trace of expert routing: for every router call, the top_k expert ids of each row and their weights.
     *
     * Holds no device memory and calls no device code: ExpertRoutingObserver copies each routing to the host and
     * hands it here. A routing waits until the block that owns its router publishes its prefill or decode output,
     * which labels it with that pass; one that is never labelled is written unlabelled, so nothing is lost on a
     * network whose blocks publish nothing.
     *
     * The file opens when the first routing is written, so a recorder that never sees one leaves no file. Every
     * member is safe to call from any thread.
     */
    export class ExpertRoutingRecorder
    {
    public:

        /// The format version the header carries; the report refuses any other.
        static constexpr std::uint16_t kFormatVersion = 1;

        /**
         * @brief A recorder that writes to file, tagging what follows with session and role until setTag.
         */
        ExpertRoutingRecorder( std::filesystem::path file, std::string session, std::string role );

        ExpertRoutingRecorder( const ExpertRoutingRecorder& ) = delete;
        ExpertRoutingRecorder& operator=( const ExpertRoutingRecorder& ) = delete;

        /// Writes every routing still waiting, unlabelled, and closes the file. Never throws.
        ~ExpertRoutingRecorder();

        /**
         * @brief Tag the routings that follow, e.g. one conversation and the agent role it plays.
         *
         * A routing still waiting for its pass is written first, unlabelled, under the tag it was routed under.
         */
        void setTag( std::string session, std::string role );

        /// How many experts the router at router_path chooses from: the width of its projection's logits.
        void expertCount( std::string_view router_path, std::uint32_t count );

        /**
         * @brief One router call: rows of top_k expert ids, row-major, and their weights when weights is not empty.
         *
         * @throws std::invalid_argument when a span's length is not rows * top_k or an id does not fit 16 bits.
         */
        void routed( std::string_view router_path, std::uint32_t rows, std::uint32_t top_k,
            std::span<const std::int32_t> experts, std::span<const float> weights );

        /**
         * @brief A component published on pass: label every waiting routing of a router below it.
         *
         * Only Prefill and Decode label; any other pass is ignored.
         */
        void finished( std::string_view path, ComputePass pass );

        /// Write what is buffered to the file.
        void flush();

        /// The trace file.
        [[nodiscard]] const std::filesystem::path& file() const noexcept;

        /// How many router calls have been recorded, written or waiting.
        [[nodiscard]] std::uint64_t routingCount() const;

    private:

        /// The record kinds the file holds, each a byte ahead of its fields.
        enum class RecordKind : std::uint8_t
        {
            Tag = 1,
            Routing = 2,
            Layer = 3
        };

        /// The pass byte a routing record carries.
        enum class RecordedPass : std::uint8_t
        {
            Unlabelled = 0,
            Prefill = 1,
            Decode = 2
        };

        /// One router call not yet written, waiting for its block to label it.
        struct WaitingRouting
        {
            std::uint32_t rows{ 0 };
            std::uint32_t top_k{ 0 };
            std::vector<std::uint16_t> experts;
            std::vector<std::uint16_t> weights;
        };

        /// One router, numbered in the order the recorder first heard of it.
        struct Layer
        {
            std::string router_path;
            std::uint32_t expert_count{ 0 };
            std::optional<WaitingRouting> waiting;
        };

        std::size_t layerIndex( std::string_view router_path );

        void writeWaiting( std::size_t layer, RecordedPass pass );

        void writeTag();

        void appendByte( std::uint8_t value );

        void appendUnsigned16( std::uint16_t value );

        void appendUnsigned32( std::uint32_t value );

        void appendText( std::string_view text );

        void flushLocked();

        static std::uint16_t toBfloat16( float value ) noexcept;

        mutable std::mutex mutex_;
        std::filesystem::path file_;
        std::string session_;
        std::string role_;
        std::vector<Layer> layers_;
        std::unordered_map<std::string, std::size_t> layer_by_router_;
        std::vector<std::byte> buffer_;
        std::ofstream stream_;
        bool header_written_{ false };
        std::uint64_t routing_count_{ 0 };
    };
}
