/**
 * @file CudaExpertTrader.ixx
 * @brief Moves the experts decode uses most into device memory while a reply is written, without stopping it.
 */

module;
#include <cuda_runtime_api.h>
#include "Kernels/Moe.cuh"

export module Compute.CudaExpertTrader;

import std;
import Compute.IExecutionContext;
import Dnn.TensorTypes;

namespace Mila::Dnn::Compute::Cuda::Moe
{
    /**
     * @brief Trades host experts for device experts, over every split bank of a network, in the background of its decode
     *        steps (Models/Qwen4-MoE.md 6.1, decision D).
     *
     * Each decode step counts the experts it chose. Every interval of tokens the counts are taken, the earlier ones
     * decayed and the new ones added, and each bank trades a host expert for a device expert while the first's score passes
     * the second's by kTradeMargin, at most kMaximumTrades of them. A trade is four steps, each after the last has finished:
     * the device expert is copied to the bank's spare host row; the table is pointed there; the host expert is copied to
     * the device row this frees; the table is pointed at it, and its host row is the next spare. So each expert has a whole
     * copy where the table points at every moment, a decode step may run between any two, and no result changes.
     *
     * The host starts copies and edits tables between passes and waits for neither. New trades are chosen only when none
     * is waiting or under way.
     *
     * Every call is made from the thread that drives the context's stream, and none during a decode recording.
     */
    export class CudaExpertTrader
    {
    public:
        /// One of an expert's codes or scales: the first row of each stack that can hold it, and the bytes a row takes.
        struct Region
        {
            std::byte* on_device{ nullptr };
            std::byte* in_host{ nullptr };

            /// The host stack's copy in the bank's staging slot, or null for a bank that is not staged.
            const std::byte* staged{ nullptr };

            std::size_t expert_bytes{ 0 };
        };

        /// A split bank: its stacks, the device arrays its kernels find experts by, and where each expert is.
        struct Bank
        {
            /// gate_up codes and scales, then down codes and scales.
            std::array<Region, kExpertCopyRegions> regions{};

            /// Four entries an expert: gate_up then down as a decode reads them, then the same as a staged prefill does.
            Int4ExpertRows* table{ nullptr };

            /// Each expert's count of decode uses.
            std::int32_t* uses{ nullptr };

            /// Each expert's row in the host stack, -1 for one on the device.
            std::int32_t* host_rows{ nullptr };

            dim_t device_experts{ 0 };

            /// One per expert: its row in the device stack, or the device's count plus its row in the host stack, which has
            /// one row more than the experts it holds.
            std::vector<dim_t> slots;
        };

        /**
         * @param context  The context whose stream runs the banks' passes.
         * @param banks    The banks addBank() may add, numbered from 0.
         * @param experts  The experts of every bank.
         * @param interval The fewest tokens decoded between two choices of trades.
         * @throws std::runtime_error when the pinned memory, the streams or the events cannot be created.
         */
        CudaExpertTrader( IExecutionContext* context, std::size_t banks, dim_t experts, dim_t interval );

        /// Waits for the copies under way.
        ~CudaExpertTrader();

        CudaExpertTrader( const CudaExpertTrader& ) = delete;
        CudaExpertTrader& operator=( const CudaExpertTrader& ) = delete;
        CudaExpertTrader( CudaExpertTrader&& ) = delete;
        CudaExpertTrader& operator=( CudaExpertTrader&& ) = delete;

        /**
         * @brief Trade the experts of @p bank, as bank @p index, from now on.
         *
         * Its stacks and arrays outlive every later advance() and finish(); call wait() before freeing them.
         *
         * @throws std::invalid_argument when an index is out of range, or the slots do not leave one host row free.
         */
        void addBank( std::size_t index, Bank bank );

        /// Where each of bank @p index's experts is, by the slots Bank describes; empty for a bank that was not added.
        [[nodiscard]] const std::vector<dim_t>& slots( std::size_t index ) const;

        /**
         * @brief Count @p tokens decoded since the last call and move the trades on, between two passes. Never waits.
         *
         * The copies of a choice are spread over the tokens that follow it, and the banks take turns.
         */
        void advance( dim_t tokens );

        /**
         * @brief Complete the trades under way, before a pass that reads whole host stacks. Those not begun are left for the
         *        next advance().
         *
         * Waits for the copies. On return every host row but the spares holds the expert the tables say.
         */
        void finish();

        /// Whether no trade is under way or waiting, and no counts are on their way to be chosen from.
        [[nodiscard]] bool isIdle() const noexcept;

        /// The experts moved into device memory since construction.
        [[nodiscard]] dim_t traded() const noexcept
        {
            return traded_;
        }

        /// Wait for the copies under way without completing their trades.
        void wait() const noexcept;

    private:
        // Chosen by replaying recorded routing through this rule (Models/Qwen4-MoE.md 6), not by measured speed: the part of
        // a score each choice keeps, the uses a host expert must lead by, and the trades a bank makes from one choice.
        static constexpr float kScoreDecay = 0.8f;
        static constexpr float kTradeMargin = 2.0f;
        static constexpr std::size_t kMaximumTrades = 8;

        // Lists of table edits, so one can be written while the card has yet to read the last few.
        static constexpr std::size_t kEditLists = 8;

        enum class Stage : std::uint8_t
        {
            Idle,
            CopyingOut,
            CopiedOut,
            CopyingIn
        };

        struct Trade
        {
            dim_t promoted{ 0 };
            dim_t demoted{ 0 };
        };

        struct BankState
        {
            Bank placed;
            std::vector<float> scores;
            std::deque<Trade> waiting;

            // The trade under way, and the device row its demoted expert gives up.
            Trade trade;
            dim_t device_row{ 0 };
            Stage stage{ Stage::Idle };

            // The host row that holds no expert.
            dim_t spare{ 0 };

            // Recorded after the bank's last copy, in whichever direction.
            cudaEvent_t copied{ nullptr };
        };

        struct EditList
        {
            ExpertTableEdit* edits{ nullptr };
            cudaEvent_t applied{ nullptr };
        };

        int device_index_{ 0 };
        cudaStream_t compute_{ nullptr };
        dim_t experts_{ 0 };
        dim_t interval_{ 0 };

        // One a direction: a stream waits where its copies change direction.
        cudaStream_t out_stream_{ nullptr };
        cudaStream_t in_stream_{ nullptr };

        std::vector<BankState> banks_;
        std::array<EditList, kEditLists> edit_lists_{};
        std::size_t next_list_{ 0 };

        // The event after the last edit of any table, null before the first.
        cudaEvent_t last_edit_{ nullptr };

        // Pinned: each bank's count array, and the counts taken from them.
        std::int32_t** uses_{ nullptr };
        std::int32_t* taken_uses_{ nullptr };
        cudaEvent_t uses_taken_{ nullptr };
        bool taking_uses_{ false };

        dim_t tokens_since_choice_{ 0 };
        dim_t copies_to_spread_{ 0 };
        std::size_t next_bank_{ 0 };
        dim_t traded_{ 0 };

        void takeUses();
        void chooseTrades();
        void settleCopies( bool wait_for_list );
        void startCopies( dim_t budget, bool begin_trades );
        void copyExpert( BankState& bank, dim_t host_row, bool out );
        [[nodiscard]] ExpertTableEdit moveTo( BankState& bank, dim_t expert, dim_t slot ) const;
        [[nodiscard]] bool isTrading() const noexcept;
        void releaseResources() noexcept;
    };
}
