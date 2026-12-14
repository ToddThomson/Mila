/**
 * @file SharedModel.ixx
 * @brief One opened model several agents converse over, each with its own saved state, taking turns on the device.
 */

export module Agents.SharedModel;

import std;
import Dnn.ModelState;
import Dnn.GenerationPause;
import Dnn.GenerateParams;
import Dnn.GenerateStatus;
import Deployment.ModelHandle;
import Agents.TurnPriority;

namespace Mila::Agents
{
    using namespace Mila::Dnn;
    using namespace Mila::Deployment;

    /**
     * @brief A model several conversations run over, one generating at a time (AssistantMasterSession.md 8.3).
     *
     * Each agent made over it takes a seat: its own saved state and a priority. A seat generates on its turn. Its
     * state goes on the device then, the state of the conversation there before it saved first; a seat whose state is
     * already there copies nothing, and a seat with no state yet reuses the prefix the caches hold. A seat generating
     * WhenIdle gives way at the model's next pause point -- between decode steps, draft rounds or prefill chunks -- to
     * a seat waiting First, and goes on once none waits, as if it had never stopped. The device is held for one
     * generation at a time, so between a response's rounds, while its calls run, others may generate.
     *
     * Shared by pointer: the model lives while an agent over it does.
     */
    export class SharedModel
    {
    public:

        /// One agent's place at the model: its saved state and its priority. Left when destroyed.
        class Seat : private GenerationPause
        {
        public:

            Seat( const Seat& ) = delete;
            Seat& operator=( const Seat& ) = delete;

            ~Seat() override;

            [[nodiscard]] TurnPriority priority() const noexcept
            {
                return priority_;
            }

            /// The model every seat shares. Generating through it directly bypasses the turns.
            [[nodiscard]] ModelHandle& handle() noexcept;

            [[nodiscard]] const ModelHandle& handle() const noexcept;

            /**
             * @brief Generate on this seat's turn: wait for it, put this conversation's state on the device, generate.
             *
             * A WhenIdle seat gives way at the model's pause points to a seat waiting First. A stop while waiting for
             * the turn returns ClientCancelled having generated nothing.
             */
            GenerateStatus generate( std::span<const std::int32_t> prompt, const std::function<void( std::int32_t )>& on_token,
                GenerateParams params, std::stop_token stop );

            /// The host memory this seat's saved state holds: none while its state is the one on the device.
            [[nodiscard]] std::size_t savedBytes() const noexcept
            {
                return state_.holdsConversation() ? state_.hostBytes() : 0;
            }

        private:

            friend class SharedModel;

            Seat( std::shared_ptr<SharedModel> model, TurnPriority priority );

            bool asked() const noexcept override;

            void pause() override;

            std::shared_ptr<SharedModel> model_;
            TurnPriority priority_;

            // Written only on this seat's turn, or by the seat whose turn it is when it takes the device from this one.
            ModelState state_;
        };

        explicit SharedModel( ModelHandle handle );

        SharedModel( const SharedModel& ) = delete;
        SharedModel& operator=( const SharedModel& ) = delete;

        /// Take a seat at the model, for an agent made over it.
        [[nodiscard]] static std::unique_ptr<Seat> join( std::shared_ptr<SharedModel> model, TurnPriority priority );

        [[nodiscard]] ModelHandle& handle() noexcept
        {
            return handle_;
        }

        [[nodiscard]] const ModelHandle& handle() const noexcept
        {
            return handle_;
        }

    private:

        /// Wait for `seat`'s turn and put its state on the device; false when `stop` came first.
        bool takeTurn( Seat& seat, std::stop_token stop );

        void endTurn( Seat& seat );

        /// Put `seat`'s conversation on the device, saving the one there first. On `seat`'s turn.
        void switchTo( Seat& seat );

        void leave( Seat& seat ) noexcept;

        ModelHandle handle_;

        std::mutex mutex_;
        std::condition_variable_any changed_;

        // Whose turn it is, and whose conversation the model holds; the second may have left.
        Seat* turn_{ nullptr };
        Seat* on_device_{ nullptr };

        // Seats waiting First, read lock-free at every pause point.
        int first_waiting_{ 0 };
        std::atomic<int> first_asking_{ 0 };
    };
}
