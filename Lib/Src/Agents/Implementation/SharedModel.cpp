/**
 * @file SharedModel.cpp
 * @brief The bodies of SharedModel's members: the turns on the device and the switch of conversations between them.
 */

module Agents.SharedModel;

import std;
import Dnn.ModelState;
import Dnn.GenerationPause;
import Dnn.GenerateParams;
import Dnn.GenerateResult;
import Dnn.GenerateStatus;
import Dnn.ILanguageModel;
import Deployment.ModelHandle;
import Agents.TurnPriority;

namespace Mila::Agents
{
    SharedModel::SharedModel( ModelHandle handle )
        : handle_( std::move( handle ) )
    {
    }

    std::unique_ptr<SharedModel::Seat> SharedModel::join( std::shared_ptr<SharedModel> model, TurnPriority priority )
    {
        if ( !model )
            throw std::invalid_argument( "SharedModel::join: no model" );

        return std::unique_ptr<Seat>( new Seat( std::move( model ), priority ) );
    }

    bool SharedModel::takeTurn( Seat& seat, std::stop_token stop )
    {
        const bool first = seat.priority_ == TurnPriority::First;

        std::unique_lock lock( mutex_ );

        if ( first )
            first_asking_.store( ++first_waiting_, std::memory_order_relaxed );

        const bool taken = changed_.wait( lock, stop, [&]
            {
                return turn_ == nullptr && ( first || first_waiting_ == 0 );
            } );

        if ( first )
            first_asking_.store( --first_waiting_, std::memory_order_relaxed );

        if ( !taken )
        {
            // A seat waiting WhenIdle may have waited on this one leaving the queue.
            changed_.notify_all();

            return false;
        }

        turn_ = &seat;
        lock.unlock();

        try
        {
            switchTo( seat );
        }
        catch ( ... )
        {
            endTurn( seat );

            throw;
        }

        return true;
    }

    void SharedModel::endTurn( Seat& seat )
    {
        {
            const std::lock_guard lock( mutex_ );

            if ( turn_ == &seat )
                turn_ = nullptr;
        }

        changed_.notify_all();
    }

    void SharedModel::switchTo( Seat& seat )
    {
        if ( on_device_ == &seat )
            return;

        ILanguageModel& model = handle_.model();

        // The seat whose turn it is owns the device, so nothing else touches the model or the leaving seat's state.
        if ( on_device_ != nullptr )
            model.saveState( on_device_->state_ );

        // A seat with no state yet goes on from what the caches hold: the prefix it shares is reused.
        if ( seat.state_.holdsConversation() )
            model.restoreState( seat.state_ );

        on_device_ = &seat;
    }

    void SharedModel::leave( Seat& seat ) noexcept
    {
        {
            const std::lock_guard lock( mutex_ );

            // What the model holds stays as a prefix the next seat may reuse; nothing will save it.
            if ( on_device_ == &seat )
                on_device_ = nullptr;

            if ( turn_ == &seat )
                turn_ = nullptr;
        }

        changed_.notify_all();
    }

    SharedModel::Seat::Seat( std::shared_ptr<SharedModel> model, TurnPriority priority )
        : model_( std::move( model ) ), priority_( priority )
    {
    }

    SharedModel::Seat::~Seat()
    {
        model_->leave( *this );
    }

    ModelHandle& SharedModel::Seat::handle() noexcept
    {
        return model_->handle_;
    }

    const ModelHandle& SharedModel::Seat::handle() const noexcept
    {
        return model_->handle_;
    }

    GenerateResult SharedModel::Seat::generate( std::span<const std::int32_t> prompt,
        const std::function<void( std::int32_t )>& on_token, GenerateParams params, std::stop_token stop )
    {
        if ( !model_->takeTurn( *this, stop ) )
            return { GenerateStatus::ClientCancelled };

        struct TurnEnd
        {
            SharedModel& model;
            Seat& seat;

            ~TurnEnd()
            {
                model.endTurn( seat );
            }
        } const turn_end{ *model_, *this };

        if ( priority_ == TurnPriority::WhenIdle )
            params.pause = this;

        return model_->handle_.model().generate( prompt, on_token, params, stop );
    }

    bool SharedModel::Seat::asked() const noexcept
    {
        return model_->first_asking_.load( std::memory_order_relaxed ) > 0;
    }

    void SharedModel::Seat::pause()
    {
        // The seat waiting First saves this conversation when it takes the device, and this turn's return restores
        // it. Taken back whatever a stop says: the model goes on with this generation once pause returns.
        model_->endTurn( *this );
        ( void )model_->takeTurn( *this, std::stop_token{} );
    }
}
