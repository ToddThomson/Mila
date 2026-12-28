/**
 * @file Logger.cpp
 * @brief The body of Logger::defaultLogger; the interface is Logger.ixx.
 */

module Logging.Logger;

import std;

// The sink derives from this module's Logger, so only an implementation unit can import it back.
import Logging.NullSink;

namespace Mila::Logging
{
    Logger& Logger::defaultLogger()
    {
        static NullSink silent;

        return defaultLogger_ ? *defaultLogger_ : silent;
    }
}
