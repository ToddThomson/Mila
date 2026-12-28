#include <gtest/gtest.h>
#include <string>
#include <string_view>
#include <source_location>
#include <vector>

import Mila;

namespace Logging::Tests
{
    using Mila::Logging::Logger;
    using Mila::Logging::LogLevel;

    /// Keeps the text of every record.
    class RecordingSink final : public Logger
    {
    public:

        std::vector<std::string> records;

        void setLevel( LogLevel ) override {}
        LogLevel getLevel() const override { return LogLevel::Trace; }
        bool isEnabled( LogLevel ) const override { return true; }

        void log( std::string_view message, LogLevel, const std::source_location& ) override { keep( message ); }
        void log_trace( std::string_view message, const std::source_location& ) override { keep( message ); }
        void log_debug( std::string_view message, const std::source_location& ) override { keep( message ); }
        void log_info( std::string_view message, const std::source_location& ) override { keep( message ); }
        void log_warning( std::string_view message, const std::source_location& ) override { keep( message ); }
        void log_error( std::string_view message, const std::source_location& ) override { keep( message ); }
        void log_critical( std::string_view message, const std::source_location& ) override { keep( message ); }

    private:

        void keep( std::string_view message ) { records.emplace_back( message ); }
    };

    /// Puts back the logger the suite had.
    class LoggerTests : public ::testing::Test
    {
    protected:
        void TearDown() override { Logger::setDefaultLogger( &before_ ); }

    private:
        Logger& before_ = Logger::defaultLogger();
    };

    TEST_F( LoggerTests, ARecordWithNoSinkIsDiscarded )
    {
        Logger::setDefaultLogger( nullptr );

        EXPECT_NO_THROW( Logger::warning( "said to nobody" ) );
        EXPECT_FALSE( Logger::defaultLogger().isEnabled( LogLevel::Critical ) );
    }

    TEST_F( LoggerTests, ARecordReachesTheRegisteredSink )
    {
        RecordingSink sink;
        Logger::setDefaultLogger( &sink );
        Logger::warning( "heard" );
        Logger::setDefaultLogger( nullptr );
        Logger::warning( "not heard" );

        EXPECT_EQ( sink.records, std::vector<std::string>{ "heard" } );
    }
}
