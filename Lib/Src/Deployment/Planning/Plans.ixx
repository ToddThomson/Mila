/**
 * @file Plans.ixx
 * @brief The planner's answer when anything fits: every plan it would offer, best first.
 *
 * The ranking lives here rather than on a plan, because a loaded model keeps the plan it runs and must not
 * carry plans it is not running. See Specifications/Deployment/Deployment.md section 3.3.
 */

export module Deployment.Plans;

import std;
export import Deployment.Plan;

namespace Mila::Deployment
{
    /**
     * @brief Loadable plans ranked by the objective (Deployment.md section 5), never empty.
     *
     * Each entry is the best plan for one set of devices the planner considered: today each allowed device alone,
     * so a request allowing one device has exactly one.
     */
    export class Plans
    {
    public:

        /**
         * @throws std::logic_error when empty: no plan is a refusal, never an empty ranking.
         */
        explicit Plans( std::vector<Plan> ranked_plans )
            : ranked_plans_( std::move( ranked_plans ) )
        {
            if ( ranked_plans_.empty() )
            {
                throw std::logic_error( "Deployment::Plans: a ranking holds at least one plan; no plan is a refusal" );
            }
        }

        /// The planner's choice: rankedPlans().front().
        [[nodiscard]] const Plan& best() const noexcept
        {
            return ranked_plans_.front();
        }

        /// Every plan, best first.
        [[nodiscard]] std::span<const Plan> rankedPlans() const noexcept
        {
            return ranked_plans_;
        }

    private:

        std::vector<Plan> ranked_plans_;
    };
}
