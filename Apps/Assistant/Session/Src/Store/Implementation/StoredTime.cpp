/**
 * @file StoredTime.cpp
 * @brief Assistant.StoredTime's bodies.
 */

module Assistant.StoredTime;

import std;

namespace Mila::Assistant
{
    namespace
    {
        bool readDigits( std::string_view text, std::size_t at, std::size_t digits, unsigned& value )
        {
            if ( at + digits > text.size() )
            {
                return false;
            }

            const char* first = text.data() + at;
            const auto [end, error] = std::from_chars( first, first + digits, value );

            return error == std::errc{} && end == first + digits;
        }

        /// The date, and the hour and minute where there are any, of a time that names no zone the program knows. Only digits a
        /// date can have are given back, since the text may be from outside.
        std::string asItStands( std::string_view text )
        {
            unsigned year = 0;
            unsigned month = 0;
            unsigned day = 0;
            unsigned hour = 0;
            unsigned minute = 0;

            const bool is_date = text.size() >= 10 && text[ 4 ] == '-' && text[ 7 ] == '-' && readDigits( text, 0, 4, year )
                && readDigits( text, 5, 2, month ) && readDigits( text, 8, 2, day )
                && std::chrono::year_month_day( std::chrono::year( static_cast<int>( year ) ), std::chrono::month( month ), std::chrono::day( day ) ).ok();

            if ( !is_date || ( text.size() > 10 && text[ 10 ] != 'T' ) )
            {
                return {};
            }

            const bool has_time = text.size() >= 16 && text[ 13 ] == ':' && readDigits( text, 11, 2, hour ) && readDigits( text, 14, 2, minute )
                && hour < 24 && minute < 60;

            return has_time ? std::format( "{:04}-{:02}-{:02} {:02}:{:02}", year, month, day, hour, minute )
                : std::format( "{:04}-{:02}-{:02}", year, month, day );
        }
    }

    // Read by hand, since libc++ has no std::chrono::parse.
    std::optional<std::chrono::sys_time<std::chrono::milliseconds>> parseStoredTime( std::string_view text )
    {
        unsigned year = 0;
        unsigned month = 0;
        unsigned day = 0;
        unsigned hour = 0;
        unsigned minute = 0;
        unsigned second = 0;
        unsigned millisecond = 0;

        const bool fields = text.size() >= 20 && text[ 4 ] == '-' && text[ 7 ] == '-' && text[ 10 ] == 'T'
            && text[ 13 ] == ':' && text[ 16 ] == ':' && text.back() == 'Z'
            && readDigits( text, 0, 4, year ) && readDigits( text, 5, 2, month ) && readDigits( text, 8, 2, day )
            && readDigits( text, 11, 2, hour ) && readDigits( text, 14, 2, minute ) && readDigits( text, 17, 2, second );

        if ( !fields )
        {
            return std::nullopt;
        }

        const std::string_view fraction = text.substr( 19, text.size() - 20 );

        if ( !fraction.empty() && !( fraction.size() == 4 && fraction[ 0 ] == '.' && readDigits( fraction, 1, 3, millisecond ) ) )
        {
            return std::nullopt;
        }

        const std::chrono::year_month_day date{ std::chrono::year( static_cast<int>( year ) ), std::chrono::month( month ), std::chrono::day( day ) };

        if ( !date.ok() || hour > 23 || minute > 59 || second > 59 )
        {
            return std::nullopt;
        }

        return std::chrono::sys_days( date ) + std::chrono::hours( hour ) + std::chrono::minutes( minute )
            + std::chrono::seconds( second ) + std::chrono::milliseconds( millisecond );
    }

    std::string localTime( std::string_view stored )
    {
        const auto when = parseStoredTime( stored );

        if ( !when )
        {
            return asItStands( stored );
        }

        const std::time_t seconds = std::chrono::system_clock::to_time_t( std::chrono::time_point_cast<std::chrono::system_clock::duration>( *when ) );

        // The C library reads the machine's zone itself, as whereAndWhen does and for its reason. Called on the turn's thread
        // alone.
#pragma warning( suppress : 4996 )
        const std::tm* local = std::localtime( &seconds );

        if ( local == nullptr )
        {
            return {};
        }

        char text[ 32 ]{};
        std::strftime( text, sizeof( text ), "%Y-%m-%d %H:%M", local );

        return text;
    }
}
