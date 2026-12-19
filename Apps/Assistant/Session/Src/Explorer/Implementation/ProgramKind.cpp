/**
 * @file ProgramKind.cpp
 * @brief A program's kind read from its PE, ELF or Mach-O header.
 */

module Assistant.ProgramKind;

import std;

namespace Mila::Assistant
{
    namespace
    {
        // Offsets in the PE format (Microsoft's PE Format documentation): e_lfanew in the DOS header, then the
        // signature, the 20-byte COFF header and the optional header, whose Subsystem field lies at 68 in both PE32 and
        // PE32+.
        constexpr std::size_t kNewHeaderOffset = 0x3c;
        constexpr std::size_t kSignatureSize = 4;
        constexpr std::size_t kCoffHeaderSize = 20;
        constexpr std::size_t kSubsystemOffset = 68;

        constexpr std::uint16_t kWindowsGui = 2;
        constexpr std::uint16_t kWindowsConsole = 3;

        std::uint32_t littleEndian32( std::string_view bytes, std::size_t at )
        {
            std::uint32_t value = 0;

            for ( std::size_t index = 0; index < 4; ++index )
            {
                const auto byte = static_cast<unsigned char>( bytes[ at + index ] );
                value |= static_cast<std::uint32_t>( byte ) << ( 8 * index );
            }

            return value;
        }

        std::uint16_t littleEndian16( std::string_view bytes, std::size_t at )
        {
            const auto low = static_cast<unsigned char>( bytes[ at ] );
            const auto high = static_cast<unsigned char>( bytes[ at + 1 ] );

            return static_cast<std::uint16_t>( low | ( high << 8 ) );
        }

        ProgramKind portableExecutableKind( std::string_view head ) noexcept
        {
            if ( head.size() < kNewHeaderOffset + 4 )
            {
                return ProgramKind::Unknown;
            }

            const std::size_t header = littleEndian32( head, kNewHeaderOffset );
            const std::size_t subsystem_at = header + kSignatureSize + kCoffHeaderSize + kSubsystemOffset;

            // Checked before adding to it, so a header offset near the top of its range cannot wrap.
            if ( header > head.size() || subsystem_at + 2 > head.size() )
            {
                return ProgramKind::Unknown;
            }

            if ( head.substr( header, kSignatureSize ) != std::string_view( "PE\0\0", kSignatureSize ) )
            {
                return ProgramKind::Unknown;
            }

            const std::uint16_t subsystem = littleEndian16( head, subsystem_at );

            if ( subsystem == kWindowsGui )
            {
                return ProgramKind::Window;
            }

            if ( subsystem == kWindowsConsole )
            {
                return ProgramKind::Console;
            }

            return ProgramKind::Unknown;
        }

        bool startsWithBytes( std::string_view head, std::initializer_list<unsigned char> bytes )
        {
            if ( head.size() < bytes.size() )
            {
                return false;
            }

            std::size_t index = 0;

            for ( const unsigned char byte : bytes )
            {
                if ( static_cast<unsigned char>( head[ index ] ) != byte )
                {
                    return false;
                }

                ++index;
            }

            return true;
        }
    }

    ProgramKind programKindOf( std::string_view head ) noexcept
    {
        if ( head.starts_with( "MZ" ) )
        {
            return portableExecutableKind( head );
        }

        const bool elf = startsWithBytes( head, { 0x7f, 'E', 'L', 'F' } );
        const bool mach_o_64 = startsWithBytes( head, { 0xcf, 0xfa, 0xed, 0xfe } );
        const bool mach_o_32 = startsWithBytes( head, { 0xce, 0xfa, 0xed, 0xfe } );
        const bool universal = startsWithBytes( head, { 0xca, 0xfe, 0xba, 0xbe } );
        const bool script = head.starts_with( "#!" );

        if ( elf || mach_o_64 || mach_o_32 || universal || script )
        {
            return ProgramKind::Console;
        }

        return ProgramKind::Unknown;
    }

    ProgramKind programKindOf( const std::filesystem::path& program )
    {
        std::error_code error;

        if ( std::filesystem::is_directory( program, error ) )
        {
            const bool bundle = program.extension() == ".app";

            return bundle ? ProgramKind::Window : ProgramKind::Unknown;
        }

        std::ifstream in( program, std::ios::binary );
        std::string head( kProgramHeadBytes, '\0' );
        in.read( head.data(), static_cast<std::streamsize>( head.size() ) );
        head.resize( static_cast<std::size_t>( in.gcount() ) );

        return programKindOf( std::string_view( head ) );
    }
}
