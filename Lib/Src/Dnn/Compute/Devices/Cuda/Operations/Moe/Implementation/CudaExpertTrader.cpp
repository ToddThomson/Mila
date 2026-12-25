/**
 * @file CudaExpertTrader.cpp
 * @brief CudaExpertTrader's bodies.
 */

module;
#include <cuda_runtime_api.h>
#include "../Kernels/Moe.cuh"

module Compute.CudaExpertTrader;

import std;
import Compute.DeviceType;
import Compute.ExecutionContext;
import Compute.IExecutionContext;
import Compute.LentCacheRows;
import Cuda.Error;
import Dnn.TensorTypes;

namespace Mila::Dnn::Compute::Cuda::Moe
{
    namespace
    {
        /// Whether the work an event follows is done; one never recorded is.
        bool isDone( cudaEvent_t event )
        {
            const cudaError_t status = cudaEventQuery( event );

            if ( status == cudaErrorNotReady )
            {
                // Left in place, the next launch's check would report it.
                cudaDiscardLastError();

                return false;
            }

            cudaCheckStatus( status );

            return true;
        }

        /// Windows holds queued work back until something asks after the stream.
        void submit( cudaStream_t stream )
        {
            const cudaError_t status = cudaStreamQuery( stream );

            if ( status == cudaErrorNotReady )
                cudaDiscardLastError();
            else
                cudaCheckStatus( status );
        }

        template<typename T>
        T* allocatePinned( std::size_t count )
        {
            void* memory = nullptr;
            cudaCheckStatus( cudaHostAlloc( &memory, count * sizeof( T ), cudaHostAllocMapped ) );

            return static_cast<T*>( memory );
        }

        cudaEvent_t createEvent()
        {
            cudaEvent_t event = nullptr;
            cudaCheckStatus( cudaEventCreateWithFlags( &event, cudaEventDisableTiming ) );

            return event;
        }
    }

    CudaExpertTrader::CudaExpertTrader( IExecutionContext* context, std::size_t banks, dim_t experts, dim_t interval )
        : experts_( experts ), interval_( interval ), banks_( banks )
    {
        const auto* cuda_context = validateExecutionContext_<DeviceType::Cuda>( context, "CudaExpertTrader" );
        device_index_ = cuda_context->getDeviceId().index;
        compute_ = cuda_context->getStream();

        // The streams belong to whichever device is current when they are created (CudaExecutionContext).
        cudaCheckStatus( cudaSetDevice( device_index_ ) );

        try
        {
            // Non-blocking: the copies must not wait on work another library puts on the legacy stream.
            cudaCheckStatus( cudaStreamCreateWithFlags( &out_stream_, cudaStreamNonBlocking ) );
            cudaCheckStatus( cudaStreamCreateWithFlags( &in_stream_, cudaStreamNonBlocking ) );

            for ( BankState& bank : banks_ )
                bank.copied = createEvent();

            // A bank has one trade under way, so one edit a list at most until there are slots.
            for ( EditList& list : edit_lists_ )
                list.applied = createEvent();

            allocateEditLists( banks );

            uses_ = allocatePinned<std::int32_t*>( banks );
            std::fill_n( uses_, banks, nullptr );
            taken_uses_ = allocatePinned<std::int32_t>( banks * static_cast<std::size_t>( experts ) );
            uses_taken_ = createEvent();
        }
        catch ( ... )
        {
            cudaDiscardLastError();
            releaseResources();

            throw;
        }
    }

    CudaExpertTrader::~CudaExpertTrader()
    {
        releaseResources();
    }

    void CudaExpertTrader::addBank( std::size_t index, Bank bank )
    {
        if ( index >= banks_.size() )
        {
            throw std::invalid_argument( std::format( "CudaExpertTrader::addBank: bank {} of {}", index, banks_.size() ) );
        }

        // Every slot but one holds an expert, and the one left over is in host memory.
        std::vector<bool> taken( static_cast<std::size_t>( experts_ + 1 ), false );
        bool valid = std::ssize( bank.slots ) == experts_ && bank.device_experts > 0 && bank.device_experts < experts_;

        for ( const dim_t slot : bank.slots )
        {
            valid = valid && slot >= 0 && slot <= experts_ && !taken[ static_cast<std::size_t>( slot ) ];

            if ( valid )
                taken[ static_cast<std::size_t>( slot ) ] = true;
        }

        const dim_t spare_slot = std::ranges::distance( taken.begin(), std::ranges::find( taken, false ) );

        if ( !valid || spare_slot < bank.device_experts )
        {
            throw std::invalid_argument( std::format( "CudaExpertTrader::addBank: bank {} holds {} experts on the device; it "
                "takes some of its {} there, the rest in host memory, and one host row free", index, bank.device_experts, experts_ ) );
        }

        BankState& state = banks_[ index ];
        state.spare = spare_slot - bank.device_experts;
        state.placed = std::move( bank );
        state.scores.assign( static_cast<std::size_t>( experts_ ), 0.0f );
        state.copied_to.assign( static_cast<std::size_t>( experts_ ), kNone );
        state.ranks.resize( static_cast<std::size_t>( experts_ ) );
        std::iota( state.ranks.begin(), state.ranks.end(), dim_t{ 0 } );
        uses_[ index ] = state.placed.uses;
    }

    void CudaExpertTrader::setRanking( std::size_t index, std::span<const std::int32_t> ranking )
    {
        BankState& bank = banks_.at( index );

        // A bank that holds every expert in one place was not added, and copies none.
        if ( bank.placed.slots.empty() )
            return;

        std::vector<dim_t> ranks( static_cast<std::size_t>( experts_ ), kNone );
        bool valid = std::ssize( ranking ) == experts_;

        for ( std::size_t rank = 0; valid && rank < ranking.size(); ++rank )
        {
            const std::int32_t expert = ranking[ rank ];
            valid = expert >= 0 && expert < experts_ && ranks[ static_cast<std::size_t>( expert ) ] == kNone;

            if ( valid )
                ranks[ static_cast<std::size_t>( expert ) ] = static_cast<dim_t>( rank );
        }

        if ( !valid )
        {
            throw std::invalid_argument( std::format(
                "CudaExpertTrader::setRanking: bank {}'s ranking names each of its {} experts once", index, experts_ ) );
        }

        bank.ranks = std::move( ranks );
    }

    bool CudaExpertTrader::lendRows( std::span<const LentCacheRows> lent )
    {
        if ( !slots_.empty() )
            throw std::logic_error( "CudaExpertTrader::lendRows: once" );

        // The banks that take slots, each no more than the experts it holds in host memory.
        std::vector<std::size_t> takers;

        for ( std::size_t index = 0; index < banks_.size(); ++index )
        {
            if ( !banks_[ index ].placed.slots.empty() )
                takers.push_back( index );
        }

        if ( takers.empty() || lent.empty() )
            return false;

        std::size_t slot_bytes = 0;

        for ( std::size_t region = 0; region < slot_offsets_.size(); ++region )
        {
            slot_offsets_[ region ] = slot_bytes;
            slot_bytes += banks_[ takers.front() ].placed.regions[ region ].expert_bytes;
        }

        slot_bytes = ( slot_bytes + kSlotAlignment - 1 ) / kSlotAlignment * kSlotAlignment;

        // Every run's last slot before any run's second to last, so each bank loses its slots as fast as the next.
        std::size_t turn = 0;

        for ( std::size_t depth = 1; !takers.empty(); ++depth )
        {
            bool fits = false;

            for ( const LentCacheRows& run : lent )
            {
                const std::size_t bytes = static_cast<std::size_t>( run.rows ) * run.row_bytes;
                const auto first = reinterpret_cast<std::uintptr_t>( run.first_row );
                const std::uintptr_t end = ( first + bytes ) / kSlotAlignment * kSlotAlignment;

                if ( takers.empty() || end < first + depth * slot_bytes )
                    continue;

                const std::size_t offset = static_cast<std::size_t>( end - first ) - depth * slot_bytes;
                turn %= takers.size();
                BankState& bank = banks_[ takers[ turn ] ];

                CopySlot slot;
                slot.memory = run.first_row + offset;
                slot.first_row = static_cast<dim_t>( offset / run.row_bytes );
                slot.bank = takers[ turn ];

                bank.copy_slots.push_back( std::ssize( slots_ ) );
                slots_.push_back( slot );
                fits = true;

                if ( std::ssize( bank.copy_slots ) == experts_ - bank.placed.device_experts )
                    takers.erase( takers.begin() + static_cast<std::ptrdiff_t>( turn ) );
                else
                    ++turn;
            }

            if ( !fits )
                break;
        }

        cudaCheckStatus( cudaSetDevice( device_index_ ) );

        for ( CopySlot& slot : slots_ )
            slot.copied = createEvent();

        // A list has at most a trade's edit a bank and one a slot, of a copy that landed or of the expert that leaves.
        allocateEditLists( banks_.size() + slots_.size() );

        return !slots_.empty();
    }

    void CudaExpertTrader::claimRows( dim_t rows, bool choose_next )
    {
        bool changes = false;

        for ( const CopySlot& slot : slots_ )
            changes = changes || slot.open != ( slot.first_row >= rows );

        if ( !changes )
            return;

        EditList& list = freeList();

        for ( std::size_t index = 0; index < slots_.size(); ++index )
        {
            CopySlot& slot = slots_[ index ];
            const bool open = slot.first_row >= rows;

            if ( slot.open && !open )
                leaveSlot( static_cast<dim_t>( index ), list );

            slot.open = open;
        }

        for ( BankState& bank : banks_ )
            std::erase_if( bank.waiting_copies, [this]( const Copy& copy ) { return !slots_[ static_cast<std::size_t>( copy.slot ) ].open; } );

        // Applied with no edits too: a copy into a slot that opens waits for the last pass that used its rows.
        applyEdits( list );

        if ( choose_next )
            tokens_since_choice_ = interval_;
    }

    void CudaExpertTrader::fillCopies( std::size_t first, std::size_t end )
    {
        EditList& list = freeList();

        // Behind whatever wrote the experts and the rows.
        cudaCheckStatus( cudaEventRecord( list.applied, compute_ ) );
        cudaCheckStatus( cudaStreamWaitEvent( in_stream_, list.applied, 0 ) );

        cudaEvent_t last_copied = nullptr;

        for ( std::size_t index = first; index < std::min( end, banks_.size() ); ++index )
        {
            BankState& bank = banks_[ index ];

            // One the bank's trade or a waiting copy names is left to them.
            if ( bank.stage != Stage::Idle || !bank.waiting.empty() || !bank.waiting_copies.empty() )
                continue;

            std::vector<dim_t> experts;

            for ( dim_t expert = 0; expert < std::ssize( bank.placed.slots ); ++expert )
            {
                if ( bank.placed.slots[ static_cast<std::size_t>( expert ) ] >= bank.placed.device_experts
                     && bank.copied_to[ static_cast<std::size_t>( expert ) ] == kNone )
                    experts.push_back( expert );
            }

            std::ranges::sort( experts, [&bank]( dim_t left, dim_t right )
            {
                const auto a = static_cast<std::size_t>( left );
                const auto b = static_cast<std::size_t>( right );

                return bank.scores[ a ] != bank.scores[ b ] ? bank.scores[ a ] > bank.scores[ b ] : bank.ranks[ a ] < bank.ranks[ b ];
            } );

            std::size_t next = 0;

            for ( const dim_t at : bank.copy_slots )
            {
                CopySlot& slot = slots_[ static_cast<std::size_t>( at ) ];

                if ( !slot.open || slot.expert != kNone || next == experts.size() )
                    continue;

                slot.expert = experts[ next++ ];
                copyToSlot( slot );
                last_copied = slot.copied;

                list.edits[ list.count++ ] = pointAtSlot( bank, slot.expert, slot );
                bank.copied_to[ static_cast<std::size_t>( slot.expert ) ] = at;
            }
        }

        if ( !last_copied )
            return;

        submit( in_stream_ );
        cudaCheckStatus( cudaStreamWaitEvent( compute_, last_copied, 0 ) );
        applyEdits( list );
    }

    void CudaExpertTrader::dropCopies( std::size_t index )
    {
        BankState& bank = banks_.at( index );

        if ( std::ranges::none_of( bank.copy_slots, [this]( dim_t at ) { return slots_[ static_cast<std::size_t>( at ) ].expert != kNone; } ) )
            return;

        EditList& list = freeList();

        for ( const dim_t at : bank.copy_slots )
            leaveSlot( at, list );

        bank.waiting_copies.clear();
        applyEdits( list );
    }

    dim_t CudaExpertTrader::copies() const noexcept
    {
        dim_t copies = 0;

        for ( const BankState& bank : banks_ )
            copies += std::ranges::count_if( bank.copied_to, []( dim_t slot ) { return slot != kNone; } );

        return copies;
    }

    const std::vector<dim_t>& CudaExpertTrader::slots( std::size_t index ) const
    {
        return banks_.at( index ).placed.slots;
    }

    void CudaExpertTrader::advance( dim_t tokens, dim_t closing_rows )
    {
        tokens_since_choice_ += tokens;

        if ( taking_uses_ && isDone( uses_taken_ ) )
        {
            taking_uses_ = false;
            chooseMoves( closing_rows );
        }

        if ( isMoving() )
        {
            // Spread over three quarters of the interval, which leaves the last trades time to finish inside it.
            const dim_t spread_tokens = std::max<dim_t>( 1, interval_ * 3 / 4 );
            moveOn( std::max<dim_t>( 1, ( copies_to_spread_ * tokens + spread_tokens - 1 ) / spread_tokens ), true, false );
        }

        if ( tokens_since_choice_ >= interval_ && isIdle() )
            takeUses();
    }

    void CudaExpertTrader::finish()
    {
        const auto underWay = []( const BankState& bank ) { return bank.stage != Stage::Idle; };

        // A copy out, then the copy in that takes its place. A trade or a copy into a slot not begun has moved nothing, and
        // what follows moves no expert, so it waits for the next decode.
        while ( std::ranges::any_of( banks_, underWay ) )
        {
            cudaCheckStatus( cudaStreamSynchronize( out_stream_ ) );
            cudaCheckStatus( cudaStreamSynchronize( in_stream_ ) );
            moveOn( std::numeric_limits<dim_t>::max(), false, true );
        }
    }

    bool CudaExpertTrader::isIdle() const noexcept
    {
        return !taking_uses_ && !isMoving();
    }

    void CudaExpertTrader::wait() const noexcept
    {
        if ( out_stream_ )
            cudaStreamSynchronize( out_stream_ );

        if ( in_stream_ )
            cudaStreamSynchronize( in_stream_ );
    }

    bool CudaExpertTrader::isMoving() const noexcept
    {
        return !copying_.empty() || std::ranges::any_of( banks_, []( const BankState& bank )
            { return bank.stage != Stage::Idle || !bank.waiting.empty() || !bank.waiting_copies.empty(); } );
    }

    void CudaExpertTrader::takeUses()
    {
        launch_moe_take_expert_uses( uses_, static_cast<int>( banks_.size() ), static_cast<int>( experts_ ), taken_uses_, compute_ );
        cudaCheckStatus( cudaEventRecord( uses_taken_, compute_ ) );

        taking_uses_ = true;
        tokens_since_choice_ = 0;
    }

    // Nothing is under way here, so every slot is where its expert is, and no expert is in two moves.
    void CudaExpertTrader::chooseMoves( dim_t closing_rows )
    {
        copies_to_spread_ = 0;

        for ( std::size_t index = 0; index < banks_.size(); ++index )
        {
            BankState& bank = banks_[ index ];

            if ( bank.placed.slots.empty() )
                continue;

            const std::int32_t* taken = taken_uses_ + index * static_cast<std::size_t>( experts_ );

            for ( std::size_t expert = 0; expert < bank.scores.size(); ++expert )
                bank.scores[ expert ] = bank.scores[ expert ] * kScoreDecay + static_cast<float>( taken[ expert ] );

            copies_to_spread_ += chooseBankMoves( bank, closing_rows );
        }
    }

    /**
     * The most used experts without a lasting place on the device, against the least used of those with one: a trade where
     * that is a permanent expert, a copy over it where it is a copy. An expert whose slot is about to close is one of the first,
     * and takes another slot without a margin, or none; its host row stays its own, so it is never traded.
     *
     * Returns the copies it takes.
     */
    dim_t CudaExpertTrader::chooseBankMoves( BankState& bank, dim_t closing_rows )
    {
        const auto score = [&bank]( dim_t expert ) { return bank.scores[ static_cast<std::size_t>( expert ) ]; };
        const auto rank = [&bank]( dim_t expert ) { return bank.ranks[ static_cast<std::size_t>( expert ) ]; };
        const auto usedMore = [&]( dim_t left, dim_t right )
            { return score( left ) != score( right ) ? score( left ) > score( right ) : rank( left ) < rank( right ); };
        const auto slotOf = [&bank]( dim_t expert ) { return bank.copied_to[ static_cast<std::size_t>( expert ) ]; };
        const auto closes = [&]( dim_t slot ) { return slots_[ static_cast<std::size_t>( slot ) ].first_row < closing_rows; };

        std::vector<dim_t> candidates;
        std::vector<dim_t> on_device;

        for ( dim_t expert = 0; expert < experts_; ++expert )
        {
            if ( bank.placed.slots[ static_cast<std::size_t>( expert ) ] < bank.placed.device_experts )
                on_device.push_back( expert );
            else if ( slotOf( expert ) == kNone || closes( slotOf( expert ) ) )
                candidates.push_back( expert );
        }

        std::vector<dim_t> empty;
        std::vector<dim_t> copied;

        for ( const dim_t slot : bank.copy_slots )
        {
            if ( slots_[ static_cast<std::size_t>( slot ) ].open && !closes( slot ) )
                ( slots_[ static_cast<std::size_t>( slot ) ].expert == kNone ? empty : copied ).push_back( slot );
        }

        const auto held = [this]( dim_t slot ) { return slots_[ static_cast<std::size_t>( slot ) ].expert; };

        std::ranges::sort( candidates, usedMore );
        std::ranges::sort( on_device, [&]( dim_t left, dim_t right ) { return usedMore( right, left ); } );
        std::ranges::sort( copied, [&]( dim_t left, dim_t right ) { return usedMore( held( right ), held( left ) ); } );

        std::size_t next_copied = 0;
        std::size_t next_device = 0;
        std::size_t exchanges = 0;

        // Filling costs no other expert its place, so it needs no margin.
        const std::size_t fills = std::min( { empty.size(), candidates.size(), kMaximumFills } );

        for ( std::size_t fill = 0; fill < fills; ++fill )
            bank.waiting_copies.push_back( { candidates[ fill ], empty[ fill ] } );

        for ( std::size_t next = fills; fills == empty.size() && next < candidates.size(); ++next )
        {
            const dim_t expert = candidates[ next ];
            const bool leaves_slot = slotOf( expert ) != kNone;
            const bool copy_left = next_copied < copied.size();
            const bool device_left = !leaves_slot && next_device < on_device.size();

            if ( ( !copy_left && !device_left ) || ( !leaves_slot && exchanges == kMaximumTrades ) )
                continue;

            // Between two equals the copy goes: one copy in, where a trade is one each way.
            const bool over_copy = copy_left
                && ( !device_left || score( held( copied[ next_copied ] ) ) <= score( on_device[ next_device ] ) );
            const dim_t least = over_copy ? held( copied[ next_copied ] ) : on_device[ next_device ];

            if ( score( expert ) <= score( least ) + ( leaves_slot ? 0.0f : kTradeMargin ) )
                continue;

            if ( over_copy )
                bank.waiting_copies.push_back( { expert, copied[ next_copied++ ] } );
            else
                bank.waiting.push_back( { expert, on_device[ next_device++ ] } );

            exchanges += leaves_slot ? 0 : 1;
        }

        // Those with a slot to leave have the least time.
        std::ranges::stable_partition( bank.waiting_copies, [&]( const Copy& copy ) { return slotOf( copy.expert ) != kNone; } );

        return static_cast<dim_t>( 2 * bank.waiting.size() + bank.waiting_copies.size() );
    }

    /// Whether the table points an expert at @p slot.
    bool CudaExpertTrader::isRead( dim_t slot ) const
    {
        const CopySlot& at = slots_[ static_cast<std::size_t>( slot ) ];

        return at.expert != kNone && banks_[ at.bank ].copied_to[ static_cast<std::size_t>( at.expert ) ] == slot;
    }

    /// Empty @p slot: its expert, where it is read from here, is read from its stack again, and the context's stream waits for a
    /// copy on its way here, so what is written next is written over it.
    void CudaExpertTrader::leaveSlot( dim_t slot, EditList& list )
    {
        CopySlot& at = slots_[ static_cast<std::size_t>( slot ) ];

        if ( at.copying )
        {
            cudaCheckStatus( cudaStreamWaitEvent( compute_, at.copied, 0 ) );
            std::erase( copying_, slot );
            at.copying = false;
        }
        else if ( isRead( slot ) )
        {
            BankState& bank = banks_[ at.bank ];

            bank.copied_to[ static_cast<std::size_t>( at.expert ) ] = kNone;
            list.edits[ list.count++ ] = pointAtStack( bank, at.expert );
        }

        at.expert = kNone;
    }

    /// The next list, once the card has read what it last held.
    CudaExpertTrader::EditList& CudaExpertTrader::freeList()
    {
        EditList& list = edit_lists_[ next_list_ ];
        cudaCheckStatus( cudaEventSynchronize( list.applied ) );
        list.count = 0;

        return list;
    }

    void CudaExpertTrader::applyEdits( EditList& list )
    {
        launch_moe_edit_expert_tables( list.edits, list.count, compute_ );
        cudaCheckStatus( cudaEventRecord( list.applied, compute_ ) );

        last_edit_ = list.applied;
        next_list_ = ( next_list_ + 1 ) % kEditLists;
    }

    void CudaExpertTrader::landCopies( EditList& list )
    {
        for ( BankState& bank : banks_ )
        {
            if ( ( bank.stage != Stage::CopyingOut && bank.stage != Stage::CopyingIn ) || !isDone( bank.copied ) )
                continue;

            if ( bank.stage == Stage::CopyingOut )
            {
                list.edits[ list.count++ ] = moveTo( bank, bank.trade.demoted, bank.placed.device_experts + bank.spare );
                bank.stage = Stage::CopiedOut;
            }
            else
            {
                const dim_t freed = bank.placed.slots[ static_cast<std::size_t>( bank.trade.promoted ) ] - bank.placed.device_experts;

                list.edits[ list.count++ ] = moveTo( bank, bank.trade.promoted, bank.device_row );
                bank.spare = freed;
                bank.stage = Stage::Idle;
                ++traded_;
            }
        }

        std::erase_if( copying_, [&]( dim_t index )
        {
            CopySlot& slot = slots_[ static_cast<std::size_t>( index ) ];

            if ( !isDone( slot.copied ) )
                return false;

            BankState& bank = banks_[ slot.bank ];
            dim_t& read_from = bank.copied_to[ static_cast<std::size_t>( slot.expert ) ];

            // The slot it leaves is read no more, and is free if it does not close after all.
            if ( read_from != kNone )
                slots_[ static_cast<std::size_t>( read_from ) ].expert = kNone;

            read_from = index;
            slot.copying = false;
            list.edits[ list.count++ ] = pointAtSlot( bank, slot.expert, slot );

            return true;
        } );
    }

    void CudaExpertTrader::moveOn( dim_t budget, bool begin, bool wait_for_list )
    {
        // Between two passes nothing waits: with every list still unread, the moves go on at the next.
        if ( !wait_for_list && !isDone( edit_lists_[ next_list_ ].applied ) )
            return;

        EditList& list = freeList();

        landCopies( list );

        std::vector<BankState*> copies_in;
        std::vector<BankState*> copies_out;
        std::vector<dim_t> copies_to_slots;

        for ( BankState& bank : banks_ )
        {
            if ( budget > 0 && bank.stage == Stage::CopiedOut )
            {
                copies_in.push_back( &bank );
                --budget;
            }
        }

        // Rounds, from the bank after the last that began a move, so every bank begins its first before any its second.
        for ( bool began = begin; began && budget > 0; )
        {
            const std::size_t first = next_bank_;
            began = false;

            for ( std::size_t turn = 0; budget > 0 && turn < banks_.size(); ++turn )
            {
                const std::size_t index = ( first + turn ) % banks_.size();
                BankState& bank = banks_[ index ];

                if ( bank.stage == Stage::Idle && !bank.waiting.empty() )
                {
                    bank.trade = bank.waiting.front();
                    bank.waiting.pop_front();
                    bank.device_row = bank.placed.slots[ static_cast<std::size_t>( bank.trade.demoted ) ];
                    bank.stage = Stage::CopyingOut;
                    copies_out.push_back( &bank );
                }
                else if ( !bank.waiting_copies.empty() )
                {
                    const Copy copy = bank.waiting_copies.front();
                    bank.waiting_copies.pop_front();

                    // The expert there is read from its stack from now on, and only then is it written over.
                    leaveSlot( copy.slot, list );

                    CopySlot& slot = slots_[ static_cast<std::size_t>( copy.slot ) ];
                    slot.expert = copy.expert;
                    slot.copying = true;
                    copying_.push_back( copy.slot );
                    copies_to_slots.push_back( copy.slot );
                }
                else
                {
                    continue;
                }

                next_bank_ = ( index + 1 ) % banks_.size();
                began = true;
                --budget;
            }
        }

        if ( list.count > 0 )
            applyEdits( list );

        // A place is overwritten only after the last pass that could read it, and none queued after the edit does.
        if ( last_edit_ )
        {
            cudaCheckStatus( cudaStreamWaitEvent( out_stream_, last_edit_, 0 ) );
            cudaCheckStatus( cudaStreamWaitEvent( in_stream_, last_edit_, 0 ) );
        }

        for ( BankState* bank : copies_in )
        {
            copyExpert( *bank, bank->placed.slots[ static_cast<std::size_t>( bank->trade.promoted ) ] - bank->placed.device_experts, false );
            bank->stage = Stage::CopyingIn;
        }

        for ( BankState* bank : copies_out )
            copyExpert( *bank, bank->spare, true );

        for ( const dim_t slot : copies_to_slots )
            copyToSlot( slots_[ static_cast<std::size_t>( slot ) ] );

        if ( !copies_in.empty() || !copies_to_slots.empty() )
            submit( in_stream_ );

        if ( !copies_out.empty() )
            submit( out_stream_ );
    }

    // Between the trade's device row and @p host_row.
    void CudaExpertTrader::copyExpert( BankState& bank, dim_t host_row, bool out )
    {
        const cudaStream_t stream = out ? out_stream_ : in_stream_;

        for ( const Region& region : bank.placed.regions )
        {
            std::byte* on_device = region.on_device + static_cast<std::size_t>( bank.device_row ) * region.expert_bytes;
            std::byte* in_host = region.in_host + static_cast<std::size_t>( host_row ) * region.expert_bytes;

            cudaCheckStatus( out
                ? cudaMemcpyAsync( in_host, on_device, region.expert_bytes, cudaMemcpyDeviceToHost, stream )
                : cudaMemcpyAsync( on_device, in_host, region.expert_bytes, cudaMemcpyHostToDevice, stream ) );
        }

        cudaCheckStatus( cudaEventRecord( bank.copied, stream ) );
    }

    /// From the host row of the slot's expert.
    void CudaExpertTrader::copyToSlot( const CopySlot& slot )
    {
        const Bank& placed = banks_[ slot.bank ].placed;
        const dim_t host_row = placed.slots[ static_cast<std::size_t>( slot.expert ) ] - placed.device_experts;

        for ( std::size_t region = 0; region < placed.regions.size(); ++region )
        {
            const Region& stack = placed.regions[ region ];

            cudaCheckStatus( cudaMemcpyAsync( slot.memory + slot_offsets_[ region ],
                stack.in_host + static_cast<std::size_t>( host_row ) * stack.expert_bytes, stack.expert_bytes,
                cudaMemcpyHostToDevice, in_stream_ ) );
        }

        cudaCheckStatus( cudaEventRecord( slot.copied, in_stream_ ) );
    }

    ExpertTableEdit CudaExpertTrader::moveTo( BankState& bank, dim_t expert, dim_t slot ) const
    {
        bank.placed.slots[ static_cast<std::size_t>( expert ) ] = slot;

        return pointAtStack( bank, expert );
    }

    ExpertTableEdit CudaExpertTrader::pointAtSlot( const BankState& bank, dim_t expert, const CopySlot& slot ) const
    {
        ExpertTableEdit edit{};

        for ( std::size_t entry = 0; entry < 4; ++entry )
        {
            const std::size_t codes = entry % 2 == 0 ? 0 : 2;

            edit.entries[ entry ] = bank.placed.table + entry * static_cast<std::size_t>( experts_ ) + expert;
            edit.rows[ entry ] = { reinterpret_cast<const std::uint8_t*>( slot.memory + slot_offsets_[ codes ] ),
                                   reinterpret_cast<const __half*>( slot.memory + slot_offsets_[ codes + 1 ] ) };
        }

        // A short prefill then stages nothing for it.
        edit.host_row = bank.placed.host_rows + expert;
        edit.row = -1;

        return edit;
    }

    ExpertTableEdit CudaExpertTrader::pointAtStack( const BankState& bank, dim_t expert ) const
    {
        const Bank& placed = bank.placed;
        const dim_t slot = placed.slots[ static_cast<std::size_t>( expert ) ];
        const bool on_device = slot < placed.device_experts;
        const auto row = static_cast<std::size_t>( on_device ? slot : slot - placed.device_experts );

        const auto rowsOf = [&]( std::size_t codes, bool staged ) -> Int4ExpertRows
        {
            const auto at = [&]( const Region& region ) -> const std::byte*
            {
                const std::byte* stack = on_device ? region.on_device
                    : staged && region.staged ? region.staged : region.in_host;

                return stack + row * region.expert_bytes;
            };

            return { reinterpret_cast<const std::uint8_t*>( at( placed.regions[ codes ] ) ),
                     reinterpret_cast<const __half*>( at( placed.regions[ codes + 1 ] ) ) };
        };

        ExpertTableEdit edit{};

        for ( std::size_t entry = 0; entry < 4; ++entry )
        {
            edit.entries[ entry ] = placed.table + entry * static_cast<std::size_t>( experts_ ) + expert;
            edit.rows[ entry ] = rowsOf( entry % 2 == 0 ? 0 : 2, entry >= 2 );
        }

        edit.host_row = placed.host_rows + expert;
        edit.row = on_device ? -1 : static_cast<std::int32_t>( row );

        return edit;
    }

    void CudaExpertTrader::allocateEditLists( std::size_t edits )
    {
        for ( EditList& list : edit_lists_ )
        {
            cudaCheckStatus( cudaEventSynchronize( list.applied ) );

            ExpertTableEdit* larger = allocatePinned<ExpertTableEdit>( edits );

            if ( list.edits )
                cudaFreeHost( list.edits );

            list.edits = larger;
        }
    }

    void CudaExpertTrader::releaseResources() noexcept
    {
        wait();

        for ( CopySlot& slot : slots_ )
        {
            if ( slot.copied )
                cudaEventDestroy( slot.copied );
        }

        for ( BankState& bank : banks_ )
        {
            if ( bank.copied )
                cudaEventDestroy( bank.copied );
        }

        for ( EditList& list : edit_lists_ )
        {
            // The card reads a list when its kernel runs.
            if ( list.applied )
            {
                cudaEventSynchronize( list.applied );
                cudaEventDestroy( list.applied );
            }

            if ( list.edits )
                cudaFreeHost( list.edits );
        }

        if ( uses_taken_ )
        {
            cudaEventSynchronize( uses_taken_ );
            cudaEventDestroy( uses_taken_ );
        }

        if ( uses_ )
            cudaFreeHost( uses_ );

        if ( taken_uses_ )
            cudaFreeHost( taken_uses_ );

        if ( out_stream_ )
            cudaStreamDestroy( out_stream_ );

        if ( in_stream_ )
            cudaStreamDestroy( in_stream_ );
    }
}
