/**
 * @file Logger.ixx
 * @brief Abstract logging interface and static facade for the Mila logging infrastructure.
 *
 * Defines the Logger base class and the static convenience methods that form
 * the primary call-site API. Concrete sink implementations (ConsoleSink, FileSink, NullSink) derive from Logger and
 * are registered via setDefaultLogger().
 *
 * Message formatting is the caller's responsibility. Use std::format at the
 * call site before passing the result to a log method:
 *
 * @code
 * auto message = std::format( "Loaded {} tensors from '{}'", count, path.string() );
 * Mila::Logging::Logger::info( message );
 * @endcode
 *
 * Until a sink is registered, which Mila::initialize() does, a log call says
 * nothing.
 */

export module Logging.Logger;

import std;
import Logging.LogLevel;

namespace Mila::Logging
{
    /**
     * @brief Abstract logging interface and static facade.
     *
     * Concrete sinks derive from this class and implement the virtual log_*
     * methods. The static convenience methods (info, warning, etc.) delegate
     * to whichever sink has been registered via setDefaultLogger().
     *
     * A record logged while no sink is registered is discarded, so a library call
     * works in a program that never chose where its log goes.
     *
     * @note This class is not copyable or movable -- sinks own resources
     *       (file handles, mutexes) that must not be duplicated.
     */
    export class Logger
    {
    public:
        virtual ~Logger() = default;

        Logger( const Logger& ) = delete;
        Logger& operator=( const Logger& ) = delete;
        Logger( Logger&& ) = delete;
        Logger& operator=( Logger&& ) = delete;

        // -------------------------------------------------------------------------
        // Default logger registration
        // -------------------------------------------------------------------------

        /**
         * @brief Registers a sink as the process-wide default logger.
         *
         * The caller retains ownership. The pointer must remain valid for the
         * lifetime of any subsequent log calls. Pass nullptr to deregister.
         *
         * @param logger Pointer to the sink to register, or nullptr to clear.
         */
        static void setDefaultLogger( Logger* logger )
        {
            defaultLogger_ = logger;
        }

        /**
         * @brief The registered default logger, or a silent one while none is registered.
         */
        static Logger& defaultLogger();

        // -------------------------------------------------------------------------
        // Static facade -- primary call-site API
        // -------------------------------------------------------------------------

        /**
         * @brief Emits a record at Trace level via the default logger.
         * @param message  The pre-formatted log message.
         * @param location Automatically captured call-site location.
         */
        static void trace( std::string_view message,
            const std::source_location& location = std::source_location::current() )
        {
            defaultLogger().log_trace( message, location );
        }

        /**
         * @brief Emits a record at Debug level via the default logger.
         * @param message  The pre-formatted log message.
         * @param location Automatically captured call-site location.
         */
        static void debug( std::string_view message,
            const std::source_location& location = std::source_location::current() )
        {
            defaultLogger().log_debug( message, location );
        }

        /**
         * @brief Emits a record at Info level via the default logger.
         * @param message  The pre-formatted log message.
         * @param location Automatically captured call-site location.
         */
        static void info( std::string_view message,
            const std::source_location& location = std::source_location::current() )
        {
            defaultLogger().log_info( message, location );
        }

        /**
         * @brief Emits a record at Warning level via the default logger.
         * @param message  The pre-formatted log message.
         * @param location Automatically captured call-site location.
         */
        static void warning( std::string_view message,
            const std::source_location& location = std::source_location::current() )
        {
            defaultLogger().log_warning( message, location );
        }

        /**
         * @brief Emits a record at Error level via the default logger.
         * @param message  The pre-formatted log message.
         * @param location Automatically captured call-site location.
         */
        static void error( std::string_view message,
            const std::source_location& location = std::source_location::current() )
        {
            defaultLogger().log_error( message, location );
        }

        /**
         * @brief Emits a record at Critical level via the default logger.
         * @param message  The pre-formatted log message.
         * @param location Automatically captured call-site location.
         */
        static void critical( std::string_view message,
            const std::source_location& location = std::source_location::current() )
        {
            defaultLogger().log_critical( message, location );
        }

        // -------------------------------------------------------------------------
        // Virtual interface -- implemented by concrete sinks
        // -------------------------------------------------------------------------

        /// @brief Emits a record at Trace level.
        virtual void log_trace( std::string_view message,
            const std::source_location& location = std::source_location::current() ) = 0;

        /// @brief Emits a record at Debug level.
        virtual void log_debug( std::string_view message,
            const std::source_location& location = std::source_location::current() ) = 0;

        /// @brief Emits a record at Info level.
        virtual void log_info( std::string_view message,
            const std::source_location& location = std::source_location::current() ) = 0;

        /// @brief Emits a record at Warning level.
        virtual void log_warning( std::string_view message,
            const std::source_location& location = std::source_location::current() ) = 0;

        /// @brief Emits a record at Error level.
        virtual void log_error( std::string_view message,
            const std::source_location& location = std::source_location::current() ) = 0;

        /// @brief Emits a record at Critical level.
        virtual void log_critical( std::string_view message,
            const std::source_location& location = std::source_location::current() ) = 0;

        /**
         * @brief Emits a record at an explicitly specified level.
         * @param message  The pre-formatted log message.
         * @param level    The severity level for this record.
         * @param location Automatically captured call-site location.
         */
        virtual void log( std::string_view message, LogLevel level,
            const std::source_location& location = std::source_location::current() ) = 0;

        /// @brief Sets the minimum level at which records are emitted.
        virtual void setLevel( LogLevel level ) = 0;

        /// @brief Returns the current minimum log level.
        virtual LogLevel getLevel() const = 0;

        /**
         * @brief Returns true if records at @p level would be emitted.
         * @param level The level to test.
         */
        virtual bool isEnabled( LogLevel level ) const = 0;

    protected:
        Logger() = default;

    private:
        inline static Logger* defaultLogger_{ nullptr };
    };
}
