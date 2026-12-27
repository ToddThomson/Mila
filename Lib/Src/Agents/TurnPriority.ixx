/**
 * @file TurnPriority.ixx
 * @brief When an agent over a shared model takes its turn on the device.
 */

export module Agents.TurnPriority;

import std;

namespace Mila::Agents
{
    /// When an agent over a SharedModel generates (Specifications/Apps/Assistant/AssistantMasterSession.md 8.3).
    export enum class TurnPriority : std::uint8_t
    {
        /// As soon as the device is free; an agent generating WhenIdle gives way to it at its next pause point.
        First,

        /// Only while no agent waits First, giving way whenever one asks.
        WhenIdle
    };
}
