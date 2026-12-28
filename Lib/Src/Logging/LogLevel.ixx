/**
 * @file LogLevel.ixx
 * @brief Severity levels for log records.
 */

export module Logging.LogLevel;

namespace Mila::Logging
{
    /**
     * @brief Severity levels for log records, ordered from most verbose to most severe.
     *
     * A sink configured at a given level will emit all records at that level
     * and above. For example, a sink at Warning will emit Warning, Error, and
     * Critical records and discard Trace, Debug, and Info.
     */
    export enum class LogLevel
    {
        Trace,    ///< Very detailed diagnostic information, typically per-operation.
        Debug,    ///< Flow-level information useful during development.
        Info,     ///< Normal operational milestones (model loaded, server ready).
        Warning,  ///< Unexpected conditions that do not prevent continued operation.
        Error,    ///< Failures that may allow the application to continue.
        Critical, ///< Severe failures likely to cause process termination.
        None      ///< Special sentinel level indicating no logging; not a valid record level. Always last.
    };
}
