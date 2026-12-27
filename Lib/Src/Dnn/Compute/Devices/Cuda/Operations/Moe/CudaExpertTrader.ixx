/**
 * @file CudaExpertTrader.ixx
 * @brief Moves the experts decode uses most into device memory while a reply is written, without stopping it, and keeps
 *        copies of more in KV cache rows no conversation has reached.
 */

module;
#include <cuda_runtime_api.h>
#include "Kernels/Moe.cuh"

export module Compute.CudaExpertTrader;

import std;
import Compute.IExecutionContext;
import Compute.LentCacheRows;
import Dnn.TensorTypes;

namespace Mila::Dnn::Compute::Cuda::Moe
{
    /**
     * @brief Trades host experts for device experts and copies others into lent cache rows, over every split bank of a
     *        network, in the background of its decode steps (Dnn/Models/Qwen4/Qwen4-MoE.md 6.1).
     *
     * Each decode step counts the experts it chose. Every interval of tokens the counts are taken, the earlier ones
     * decayed and the new ones added, and each bank trades a host expert for a device expert while the first's score passes
     * the second's by kTradeMargin, at most kMaximumTrades of them. A trade is four steps, each after the last has finished:
     * the device expert is copied to the bank's spare host row; the table is pointed there; the host expert is copied to
     * the device row this frees; the table is pointed at it, and its host row is the next spare. So each expert has a whole
     * copy where the table points at every moment, a decode step may run between any two, and no result changes.
     *
     * A slot is room for one expert in the rows lendRows() is given, and belongs to one bank. A copy there is a host
     * expert's second place: its host row keeps the original, so dropping the copy is a table edit. An expert with a copy
     * is never traded, since a trade gives its host row to another. claimRows() closes the slots a conversation reaches.
     *
     * The host starts copies and edits tables between passes and waits for neither. New trades and copies are chosen only
     * when none is waiting or under way.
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

        /// The order bank @p index's experts are copied in where their uses are equal, as before the first decode: every
        /// expert once, the first to be copied first. By index until it is given.
        void setRanking( std::size_t index, std::span<const std::int32_t> ranking );

        /**
         * @brief Divide @p lent into slots, a layer's worth of rows at a time from the end, among the banks added so far.
         *
         * Every slot is open and empty. The rows outlive every later call; call wait() before freeing them.
         *
         * @return Whether there is a slot.
         */
        bool lendRows( std::span<const LentCacheRows> lent );

        /**
         * @brief Rows [0, @p rows) of every lent run are their owner's from the next pass on, and the others are not.
         *
         * Closes the slots that reach into them: an expert read from one is read from host memory again, ordered on the
         * context's stream after the passes queued before, and a copy on its way there is waited for by that stream, not by
         * the host. Opens, empty, those past them.
         *
         * @param choose_next Whether the next advance() chooses copies anew, not an interval from the last choice: the
         *                    rows were claimed or given back many at once.
         */
        void claimRows( dim_t rows, bool choose_next );

        /// Fill the open slots of banks [first, end) with copies, by use and then ranking, the slots a conversation reaches last
        /// first. The passes queued afterwards read them. For a load, once the banks hold their weights.
        void fillCopies( std::size_t first, std::size_t end );

        /// Read every expert of bank @p index from its stacks again, and forget its copies.
        void dropCopies( std::size_t index );

        /// The experts read from a slot, over every bank.
        [[nodiscard]] dim_t copies() const noexcept;

        /// Where each of bank @p index's experts is, by the slots Bank describes; empty for a bank that was not added. A copy
        /// changes nothing here.
        [[nodiscard]] const std::vector<dim_t>& slots( std::size_t index ) const;

        /**
         * @brief Count @p tokens decoded since the last call and move the trades and copies on, between two passes. Never
         *        waits.
         *
         * The copies of a choice are spread over the tokens that follow it, and the banks take turns.
         *
         * @param closing_rows The rows claimRows() will have been given before a copy chosen later could land. A choice puts
         *                     nothing in the slots that reach into them, and finds their experts another.
         */
        void advance( dim_t tokens, dim_t closing_rows = 0 );

        /**
         * @brief Complete the trades under way, before a pass that reads whole host stacks. Those not begun are left for the
         *        next advance().
         *
         * Waits for the copies. On return every host row but the spares holds the expert the tables say.
         */
        void finish();

        /// Whether no trade or copy is under way or waiting, and no counts are on their way to be chosen from.
        [[nodiscard]] bool isIdle() const noexcept;

        /// The experts moved into device memory since construction.
        [[nodiscard]] dim_t traded() const noexcept
        {
            return traded_;
        }

        /// Wait for the copies under way without completing their trades.
        void wait() const noexcept;

    private:
        // Chosen by replaying recorded routing through this rule (Dnn/Models/Qwen4/Qwen4-MoE.md 6), not by measured speed: the part of
        // a score each choice keeps, the uses a host expert must lead by, and the trades a bank makes from one choice.
        static constexpr float kScoreDecay = 0.8f;
        static constexpr float kTradeMargin = 2.0f;
        static constexpr std::size_t kMaximumTrades = 8;

        // The empty slots a bank fills from one choice, which push no expert out. Twice kMaximumTrades by judgement, not
        // measured.
        static constexpr std::size_t kMaximumFills = 16;

        // Where a slot begins, as the device's allocations do for the stacks.
        static constexpr std::size_t kSlotAlignment = 256;

        // Lists of table edits, so one can be written while the card has yet to read the last few.
        static constexpr std::size_t kEditLists = 8;

        static constexpr dim_t kNone = -1;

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

        /// Room for one copy. Its expert's table entries point here once the copy is whole; an expert on its way to a second
        /// slot is still read from its first.
        struct CopySlot
        {
            std::byte* memory{ nullptr };

            // The first of the lent rows it reaches into.
            dim_t first_row{ 0 };

            std::size_t bank{ 0 };
            bool open{ true };

            // The expert whose copy is here or on its way, or none.
            dim_t expert{ kNone };
            bool copying{ false };

            // Recorded after the last copy into it.
            cudaEvent_t copied{ nullptr };
        };

        struct Copy
        {
            dim_t expert{ 0 };
            dim_t slot{ 0 };
        };

        struct BankState
        {
            Bank placed;
            std::vector<float> scores;
            std::deque<Trade> waiting;

            // Each expert's place in the ranking.
            std::vector<dim_t> ranks;

            // The bank's slots, the last a conversation reaches first; and the slot each expert is read from, or none.
            std::vector<dim_t> copy_slots;
            std::vector<dim_t> copied_to;
            std::deque<Copy> waiting_copies;

            // The trade under way, and the device row its demoted expert gives up.
            Trade trade;
            dim_t device_row{ 0 };
            Stage stage{ Stage::Idle };

            // The host row that holds no expert.
            dim_t spare{ 0 };

            // Recorded after the bank's last copy, in whichever direction.
            cudaEvent_t copied{ nullptr };
        };

        /// Of edits of different experts: the kernel applies them in no order.
        struct EditList
        {
            ExpertTableEdit* edits{ nullptr };
            int count{ 0 };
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

        std::vector<CopySlot> slots_;

        // The slots a copy is on its way to.
        std::vector<dim_t> copying_;

        // Where each region of an expert is in a slot.
        std::array<std::size_t, kExpertCopyRegions> slot_offsets_{};

        dim_t tokens_since_choice_{ 0 };
        dim_t copies_to_spread_{ 0 };
        std::size_t next_bank_{ 0 };
        dim_t traded_{ 0 };

        void takeUses();
        void chooseMoves( dim_t closing_rows );
        dim_t chooseBankMoves( BankState& bank, dim_t closing_rows );
        void moveOn( dim_t budget, bool begin, bool wait_for_list );
        void landCopies( EditList& list );
        void copyExpert( BankState& bank, dim_t host_row, bool out );
        void copyToSlot( const CopySlot& slot );
        void leaveSlot( dim_t slot, EditList& list );
        EditList& freeList();
        void applyEdits( EditList& list );
        [[nodiscard]] bool isRead( dim_t slot ) const;
        [[nodiscard]] ExpertTableEdit moveTo( BankState& bank, dim_t expert, dim_t slot ) const;
        [[nodiscard]] ExpertTableEdit pointAtStack( const BankState& bank, dim_t expert ) const;
        [[nodiscard]] ExpertTableEdit pointAtSlot( const BankState& bank, dim_t expert, const CopySlot& slot ) const;
        [[nodiscard]] bool isMoving() const noexcept;
        void allocateEditLists( std::size_t edits );
        void releaseResources() noexcept;
    };
}
