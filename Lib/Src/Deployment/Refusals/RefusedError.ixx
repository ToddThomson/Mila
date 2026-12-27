/**
 * @file RefusedError.ixx
 * @brief What load( path, request ) throws when the planner refuses: the refusal itself, with a message that
 *        names the reason and the numbers.
 *
 * std::bad_expected_access names no reason, so a load that has nothing to return throws this instead.
 */

export module Deployment.RefusedError;

import std;
export import Deployment.Refusal;

namespace Mila::Deployment
{
    /**
     * @brief A refused deployment, thrown by a load that had no plan to execute.
     */
    export class RefusedError : public std::runtime_error
    {
    public:

        RefusedError( std::string_view caller, const Refusal& refusal )
            : std::runtime_error( std::string( caller ) + ": refused -- " + refusal.toString() ),
              refusal_( refusal )
        {
        }

        [[nodiscard]] const Refusal& refusal() const noexcept
        {
            return refusal_;
        }

    private:

        Refusal refusal_;
    };
}
