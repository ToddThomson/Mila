/**
 * @file Assistant.TaskPlan.ixx
 * @brief Get Things Done's plan: the steps the model made for work it was asked to do, each pending, in progress,
 *        done, skipped or failed (MilaAssistant.md 3.1).
 */

export module Assistant.TaskPlan;

import std;
import nlohmann.json;

namespace Mila::Assistant
{
    /**
     * @brief The plan of one conversation, kept by the two tools that change it.
     *
     * `make_plan` replaces the plan and starts its first step: Mila makes the plan for work it was asked to do, and
     * proposes nothing (Todd, 2026-12-13: "The model is building/making/creating a plan"). Both run without asking,
     * since they change nothing outside Mila; `update_step` marks a step, one call a step. A failure throws, and the
     * model reads its message.
     */
    export class TaskPlan
    {
    public:

        static constexpr std::string_view kMakeName = "make_plan";
        static constexpr std::string_view kUpdateName = "update_step";

        /// `steps`: one step a line, at least two. The plan becomes those steps, the first in progress.
        std::string make( const std::string& arguments_text )
        {
            const auto arguments = nlohmann::json::parse( arguments_text );
            const std::string text = arguments.at( "steps" ).get<std::string>();
            std::vector<Step> steps;

            for ( const auto line : std::views::split( text, '\n' ) )
            {
                std::string step( line.begin(), line.end() );
                trimStep( step );

                if ( !step.empty() )
                    steps.push_back( { std::move( step ), "pending" } );
            }

            if ( steps.empty() )
                throw std::runtime_error( "the plan has no steps; give one step a line" );

            // One step is the work itself, shown twice and marked by nobody (Todd's household spending run, 2026-12-13).
            if ( steps.size() == 1 )
                throw std::runtime_error( "a plan has two steps or more; for one piece of work, do it without a plan" );

            if ( steps.size() > kMostSteps )
                throw std::runtime_error( std::format( "a plan has at most {} steps; join some", kMostSteps ) );

            steps_ = std::move( steps );

            // What the person asked for is done, not put to them again (Todd, 2026-12-12: "If the user asks for something
            // then the model should do it"), so the first step starts here: the model told to start it itself marked it
            // done before any work, in Todd's first project-app run the same day.
            steps_.front().status = "in_progress";

            return std::format( "The plan of {} steps is shown to the user, and step 1 is in progress: do its work now. Mark each "
                "step done when it is finished, or failed when you could not do it.", steps_.size() );
        }

        /**
         * Closes the step in progress as failed, for a reply that ended with its last try failed and the step unmarked:
         * the person sees what happened, not work still under way (Todd, 2026-12-13: "The plan WAS tried but it failed").
         * @return Whether a step was closed.
         */
        bool failOpenStep()
        {
            for ( Step& step : steps_ )
            {
                if ( step.status == "in_progress" )
                {
                    step.status = "failed";

                    return true;
                }
            }

            return false;
        }

        /**
         * `step`, from 1, and `status`: done, skipped or in_progress. One call a step: a step marked done or skipped
         * starts the next one still pending, and a step marked closes every earlier step still open as done, since the
         * model moved on from it (MilaAssistant.md 3.1).
         */
        std::string update( const std::string& arguments_text )
        {
            const auto arguments = nlohmann::json::parse( arguments_text );
            const std::int64_t number = arguments.at( "step" ).get<std::int64_t>();
            const std::string status = arguments.at( "status" ).get<std::string>();

            if ( steps_.empty() )
                throw std::runtime_error( "there is no plan yet; make one with make_plan" );

            if ( number < 1 || number > static_cast<std::int64_t>( steps_.size() ) )
                throw std::runtime_error( std::format( "the plan has steps 1 to {}, not {}", steps_.size(), number ) );

            if ( status != "in_progress" && status != "done" && status != "skipped" && status != "failed" )
                throw std::runtime_error( std::format( "a step's status is in_progress, done, skipped or failed, not '{}'", status ) );

            const std::size_t marked = static_cast<std::size_t>( number - 1 );

            // Marking one step at a time left the model with marks to catch up on: Gemma 4 26B-A4B thought for 642 s
            // about it once (2026-11-27), and repeated "I'll mark 6 as done. Then 7 as done." for 16,000 tokens in Todd's
            // tenth walk (2026-11-28) until he stopped it.
            std::vector<std::size_t> closed;

            for ( std::size_t index = 0; index < marked; ++index )
            {
                if ( steps_[ index ].status == "pending" || steps_[ index ].status == "in_progress" )
                {
                    steps_[ index ].status = "done";
                    closed.push_back( index + 1 );
                }
            }

            steps_[ marked ].status = status;

            std::optional<std::size_t> started;

            // Only while no step is under way: a step marked done again, with the next already started, once started a
            // third, and two steps in progress kept Gemma 4 26B-A4B marking step 4 done for 873 rounds (replay of
            // Todd's walk 11, 2026-11-28).
            const bool under_way = std::ranges::any_of( steps_, []( const Step& step ) { return step.status == "in_progress"; } );

            // A failed step starts nothing after it: the work stopped there, and the person is told why.
            if ( status != "in_progress" && status != "failed" && !under_way )
            {
                for ( std::size_t index = marked + 1; index < steps_.size(); ++index )
                {
                    if ( steps_[ index ].status == "pending" )
                    {
                        steps_[ index ].status = "in_progress";
                        started = index + 1;

                        break;
                    }
                }
            }

            const auto finished = std::ranges::count_if( steps_, []( const Step& step ) { return step.status == "done" || step.status == "skipped"; } );
            std::string result = std::format( "Step {} is {}", number, status );

            if ( !closed.empty() )
                result += std::format( ", and step{} {} before it {} now done too", closed.size() == 1 ? "" : "s", numbered( closed ),
                    closed.size() == 1 ? "is" : "are" );

            if ( started.has_value() )
                result += std::format( "; step {} is now in progress", *started );

            return result + std::format( "; {} of {} steps are finished.", finished, steps_.size() );
        }

        /// Whether every step is done or skipped, or one failed, which ends the plan's work.
        [[nodiscard]] bool finished() const noexcept
        {
            const bool failed = std::ranges::any_of( steps_, []( const Step& step ) { return step.status == "failed"; } );

            return !steps_.empty() && ( failed || std::ranges::all_of( steps_, []( const Step& step )
                {
                    return step.status == "done" || step.status == "skipped";
                } ) );
        }

        void clear() noexcept
        {
            steps_.clear();
        }

        /// The plan as `session.state` and the stored conversation carry it: [{text, status}], or null with none.
        [[nodiscard]] nlohmann::json toJson() const
        {
            if ( steps_.empty() )
                return nullptr;

            nlohmann::json steps = nlohmann::json::array();

            for ( const Step& step : steps_ )
                steps.push_back( { { "text", step.text }, { "status", step.status } } );

            return steps;
        }

        /// The step in progress, for a file written during it (AssistantInterface.md 4.9); null when none is.
        [[nodiscard]] nlohmann::json currentStep() const
        {
            for ( const Step& step : steps_ )
            {
                if ( step.status == "in_progress" )
                {
                    return step.text;
                }
            }

            return nullptr;
        }

        /// A stored plan, as toJson() wrote it; anything else is no plan.
        void restore( const nlohmann::json& stored )
        {
            steps_.clear();

            if ( !stored.is_array() )
                return;

            for ( const nlohmann::json& step : stored )
            {
                if ( step.is_object() && step.value( "text", nlohmann::json() ).is_string() )
                    steps_.push_back( { step[ "text" ].get<std::string>(), step.value( "status", std::string( "pending" ) ) } );
            }
        }

    private:

        static constexpr std::size_t kMostSteps = 20;

        struct Step
        {
            std::string text;
            std::string status;
        };

        /// Step numbers as a sentence names them: 1, 2 and 3.
        static std::string numbered( const std::vector<std::size_t>& numbers )
        {
            std::string listed;

            for ( std::size_t at = 0; at < numbers.size(); ++at )
                listed += std::format( "{}{}", at == 0 ? "" : at + 1 == numbers.size() ? " and " : ", ", numbers[ at ] );

            return listed;
        }

        /// A step as written in a list: its bullet or number and the spaces around it are not the step.
        static void trimStep( std::string& step )
        {
            std::size_t first = step.find_first_not_of( " \t\r" );

            if ( first == std::string::npos )
            {
                step.clear();

                return;
            }

            if ( step[ first ] == '-' || step[ first ] == '*' )
            {
                ++first;
            }
            else
            {
                const std::size_t digits = step.find_first_not_of( "0123456789", first );

                if ( digits != first && digits != std::string::npos && ( step[ digits ] == '.' || step[ digits ] == ')' ) )
                    first = digits + 1;
            }

            first = step.find_first_not_of( " \t", first );
            const auto last = step.find_last_not_of( " \t\r" );

            step = first == std::string::npos || first > last ? std::string() : step.substr( first, last - first + 1 );
        }

        std::vector<Step> steps_;
    };
}
