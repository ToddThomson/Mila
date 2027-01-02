#include <gtest/gtest.h>
#include <cstdlib>
#include <filesystem>
#include <string>

import Mila;

namespace
{
    /// The models the suite opens by name are the test store's (make_test_store.py), not the person's own, unless
    /// MILA_CACHE_DIR names another.
    void useTheTestStore()
    {
        const std::string store = ( std::filesystem::path( TEST_DATA_DIR ) / "TestStore" ).string();

        if ( Mila::Distribution::readEnvironmentVariable( "MILA_CACHE_DIR" ) || !std::filesystem::exists( store ) )
            return;

#ifdef _WIN32
        _putenv_s( "MILA_CACHE_DIR", store.c_str() );
#else
        setenv( "MILA_CACHE_DIR", store.c_str(), 1 );
#endif
    }
}

class FailureThresholdListener : public testing::EmptyTestEventListener {
private:
    int max_failures_;
    int failure_count_;

public:
    explicit FailureThresholdListener( int max_failures )
        : max_failures_( max_failures ), failure_count_( 0 ) {}

    void OnTestPartResult( const testing::TestPartResult& test_part_result ) override {
        if ( test_part_result.failed() ) {
            ++failure_count_;

            if ( failure_count_ >= max_failures_ ) {
                std::cerr << "\n*** TEST RUN ABORTED AFTER " << max_failures_
                    << " FAILURES ***\n" << std::endl;
                // Force exit after max failures reached
                std::exit( 1 );
            }
        }
    }
};

int main( int argc, char** argv ) {
    // Mila::initialize() is not called: the suite runs as a program that skips it, so what needed the call fails here.
    ::testing::InitGoogleTest( &argc, argv );
    useTheTestStore();

    // testing::GTEST_FLAG(break_on_failure) = true;

    const int MAX_FAILURES = 10;
    //auto& listeners = testing::UnitTest::GetInstance()->listeners();
    //listeners.Append( new FailureThresholdListener( MAX_FAILURES ) );

    return RUN_ALL_TESTS();
}