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

            // A bank has one trade under way, so one edit a list at most.
            for ( EditList& list : edit_lists_ )
            {
                list.edits = allocatePinned<ExpertTableEdit>( banks );
                list.applied = createEvent();
            }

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
        uses_[ index ] = state.placed.uses;
    }

    const std::vector<dim_t>& CudaExpertTrader::slots( std::size_t index ) const
    {
        return banks_.at( index ).placed.slots;
    }

    void CudaExpertTrader::advance( dim_t tokens )
    {
        tokens_since_choice_ += tokens;

        if ( taking_uses_ && isDone( uses_taken_ ) )
        {
            taking_uses_ = false;
            chooseTrades();
        }

        if ( isTrading() )
        {
            settleCopies( false );

            // Spread over three quarters of the interval, which leaves the last trades time to finish inside it.
            const dim_t spread_tokens = std::max<dim_t>( 1, interval_ * 3 / 4 );
            startCopies( std::max<dim_t>( 1, ( copies_to_spread_ * tokens + spread_tokens - 1 ) / spread_tokens ), true );
        }

        if ( tokens_since_choice_ >= interval_ && isIdle() )
            takeUses();
    }

    void CudaExpertTrader::finish()
    {
        const auto underWay = []( const BankState& bank ) { return bank.stage != Stage::Idle; };

        // At most twice: a copy out, then the copy in that takes its place. A trade not begun has moved nothing, and what
        // follows moves no expert, so it waits for the next decode.
        while ( std::ranges::any_of( banks_, underWay ) )
        {
            startCopies( std::numeric_limits<dim_t>::max(), false );
            cudaCheckStatus( cudaStreamSynchronize( out_stream_ ) );
            cudaCheckStatus( cudaStreamSynchronize( in_stream_ ) );
            settleCopies( true );
        }
    }

    bool CudaExpertTrader::isIdle() const noexcept
    {
        return !taking_uses_ && !isTrading();
    }

    void CudaExpertTrader::wait() const noexcept
    {
        if ( out_stream_ )
            cudaStreamSynchronize( out_stream_ );

        if ( in_stream_ )
            cudaStreamSynchronize( in_stream_ );
    }

    bool CudaExpertTrader::isTrading() const noexcept
    {
        return std::ranges::any_of( banks_, []( const BankState& bank )
            { return bank.stage != Stage::Idle || !bank.waiting.empty(); } );
    }

    void CudaExpertTrader::takeUses()
    {
        launch_moe_take_expert_uses( uses_, static_cast<int>( banks_.size() ), static_cast<int>( experts_ ), taken_uses_, compute_ );
        cudaCheckStatus( cudaEventRecord( uses_taken_, compute_ ) );

        taking_uses_ = true;
        tokens_since_choice_ = 0;
    }

    // Nothing is under way here, so every slot is where its expert is, and no expert is in two trades.
    void CudaExpertTrader::chooseTrades()
    {
        dim_t chosen = 0;

        for ( std::size_t index = 0; index < banks_.size(); ++index )
        {
            BankState& bank = banks_[ index ];

            if ( bank.placed.slots.empty() )
                continue;

            const std::int32_t* taken = taken_uses_ + index * static_cast<std::size_t>( experts_ );
            std::vector<dim_t> on_device;
            std::vector<dim_t> in_host;

            for ( dim_t expert = 0; expert < experts_; ++expert )
            {
                const auto at = static_cast<std::size_t>( expert );
                bank.scores[ at ] = bank.scores[ at ] * kScoreDecay + static_cast<float>( taken[ at ] );

                ( bank.placed.slots[ at ] < bank.placed.device_experts ? on_device : in_host ).push_back( expert );
            }

            const auto score = [&bank]( dim_t expert ) { return bank.scores[ static_cast<std::size_t>( expert ) ]; };

            // The most used in host memory against the least used on the device; equal scores keep their order.
            std::ranges::stable_sort( in_host, std::ranges::greater{}, score );
            std::ranges::stable_sort( on_device, std::ranges::less{}, score );

            const std::size_t pairs = std::min( { in_host.size(), on_device.size(), kMaximumTrades } );

            for ( std::size_t pair = 0; pair < pairs && score( in_host[ pair ] ) > score( on_device[ pair ] ) + kTradeMargin; ++pair )
            {
                bank.waiting.push_back( { in_host[ pair ], on_device[ pair ] } );
                ++chosen;
            }
        }

        copies_to_spread_ = 2 * chosen;
    }

    void CudaExpertTrader::settleCopies( bool wait_for_list )
    {
        EditList& list = edit_lists_[ next_list_ ];

        if ( wait_for_list )
            cudaCheckStatus( cudaEventSynchronize( list.applied ) );
        else if ( !isDone( list.applied ) )
            return;

        int edits = 0;

        for ( BankState& bank : banks_ )
        {
            if ( ( bank.stage != Stage::CopyingOut && bank.stage != Stage::CopyingIn ) || !isDone( bank.copied ) )
                continue;

            if ( bank.stage == Stage::CopyingOut )
            {
                list.edits[ edits++ ] = moveTo( bank, bank.trade.demoted, bank.placed.device_experts + bank.spare );
                bank.stage = Stage::CopiedOut;
            }
            else
            {
                const dim_t freed = bank.placed.slots[ static_cast<std::size_t>( bank.trade.promoted ) ] - bank.placed.device_experts;

                list.edits[ edits++ ] = moveTo( bank, bank.trade.promoted, bank.device_row );
                bank.spare = freed;
                bank.stage = Stage::Idle;
                ++traded_;
            }
        }

        if ( edits == 0 )
            return;

        launch_moe_edit_expert_tables( list.edits, edits, compute_ );
        cudaCheckStatus( cudaEventRecord( list.applied, compute_ ) );

        last_edit_ = list.applied;
        next_list_ = ( next_list_ + 1 ) % kEditLists;
    }

    void CudaExpertTrader::startCopies( dim_t budget, bool begin_trades )
    {
        // A place is overwritten only after the last pass that could read it, and none queued after the edit does.
        if ( last_edit_ )
        {
            cudaCheckStatus( cudaStreamWaitEvent( out_stream_, last_edit_, 0 ) );
            cudaCheckStatus( cudaStreamWaitEvent( in_stream_, last_edit_, 0 ) );
        }

        bool copies_in = false;
        bool copies_out = false;

        for ( BankState& bank : banks_ )
        {
            if ( budget == 0 )
                break;

            if ( bank.stage != Stage::CopiedOut )
                continue;

            copyExpert( bank, bank.placed.slots[ static_cast<std::size_t>( bank.trade.promoted ) ] - bank.placed.device_experts, false );
            bank.stage = Stage::CopyingIn;
            copies_in = true;
            --budget;
        }

        // From the bank after the last that began one, so every bank begins its first before any its second.
        const std::size_t first = next_bank_;

        for ( std::size_t turn = 0; begin_trades && budget > 0 && turn < banks_.size(); ++turn )
        {
            const std::size_t index = ( first + turn ) % banks_.size();
            BankState& bank = banks_[ index ];

            if ( bank.stage != Stage::Idle || bank.waiting.empty() )
                continue;

            bank.trade = bank.waiting.front();
            bank.waiting.pop_front();
            bank.device_row = bank.placed.slots[ static_cast<std::size_t>( bank.trade.demoted ) ];

            copyExpert( bank, bank.spare, true );
            bank.stage = Stage::CopyingOut;
            next_bank_ = ( index + 1 ) % banks_.size();
            copies_out = true;
            --budget;
        }

        if ( copies_in )
            submit( in_stream_ );

        if ( copies_out )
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

    ExpertTableEdit CudaExpertTrader::moveTo( BankState& bank, dim_t expert, dim_t slot ) const
    {
        Bank& placed = bank.placed;
        placed.slots[ static_cast<std::size_t>( expert ) ] = slot;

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

    void CudaExpertTrader::releaseResources() noexcept
    {
        wait();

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
