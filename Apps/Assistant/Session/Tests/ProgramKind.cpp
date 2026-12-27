/**
 * @file ProgramKind.cpp
 * @brief A program's kind read from its own header: a Windows program with the graphical subsystem has a window of its
 *        own, one with the console subsystem runs in a console, and a file that is no program is neither
 *        (Apps/Assistant/AssistantWindowPrograms.md 5).
 */

#include <gtest/gtest.h>
#include <cstdint>
#include <filesystem>
#include <format>
#include <fstream>
#include <string>
#include <string_view>

import Assistant.ProgramKind;

namespace Mila::Tests::Apps::Assistant
{
    using namespace Mila::Assistant;

    namespace
    {
        constexpr std::size_t kNewHeader = 0x80;

        // The subsystem lies past the signature, the COFF header and 68 bytes into the optional header.
        constexpr std::size_t kSubsystem = kNewHeader + 4 + 20 + 68;

        void putLittleEndian( std::string& bytes, std::size_t at, std::uint32_t value, std::size_t size )
        {
            for ( std::size_t index = 0; index < size; ++index )
            {
                bytes[ at + index ] = static_cast<char>( ( value >> ( 8 * index ) ) & 0xff );
            }
        }

        /// The first bytes of a Windows program whose optional header names @p subsystem.
        std::string portableExecutable( std::uint16_t subsystem )
        {
            std::string bytes( 512, '\0' );
            bytes[ 0 ] = 'M';
            bytes[ 1 ] = 'Z';
            putLittleEndian( bytes, 0x3c, static_cast<std::uint32_t>( kNewHeader ), 4 );
            bytes.replace( kNewHeader, 4, std::string_view( "PE\0\0", 4 ) );
            putLittleEndian( bytes, kSubsystem, subsystem, 2 );

            return bytes;
        }
    }

    TEST( ProgramKind, AGraphicalWindowsProgramHasAWindowBesideAConsoleOneThatRunsInAConsole )
    {
        EXPECT_EQ( programKindOf( std::string_view( portableExecutable( 2 ) ) ), ProgramKind::Window );
        EXPECT_EQ( programKindOf( std::string_view( portableExecutable( 3 ) ) ), ProgramKind::Console );
    }

    TEST( ProgramKind, AnotherSubsystemOrABrokenHeaderIsUnknownBesideAWholeOne )
    {
        // A driver, EFI or a header cut short is not one Mila runs in either way.
        EXPECT_EQ( programKindOf( std::string_view( portableExecutable( 1 ) ) ), ProgramKind::Unknown );
        EXPECT_EQ( programKindOf( std::string_view( portableExecutable( 2 ) ).substr( 0, kSubsystem ) ), ProgramKind::Unknown );

        std::string no_signature = portableExecutable( 2 );
        no_signature[ kNewHeader ] = 'X';
        EXPECT_EQ( programKindOf( std::string_view( no_signature ) ), ProgramKind::Unknown );

        std::string far_header = portableExecutable( 2 );
        putLittleEndian( far_header, 0x3c, 0xfffffff0u, 4 );
        EXPECT_EQ( programKindOf( std::string_view( far_header ) ), ProgramKind::Unknown ) << "an offset past the head";

        EXPECT_EQ( programKindOf( std::string_view( portableExecutable( 2 ) ) ), ProgramKind::Window );
    }

    TEST( ProgramKind, AnElfOrMachOProgramOrAScriptRunsInAConsoleBesideTextThatIsNoProgram )
    {
        EXPECT_EQ( programKindOf( std::string_view( "\x7f" "ELF\x02\x01\x01", 7 ) ), ProgramKind::Console );
        EXPECT_EQ( programKindOf( std::string_view( "\xcf\xfa\xed\xfe\x07\x00", 6 ) ), ProgramKind::Console );
        EXPECT_EQ( programKindOf( std::string_view( "#!/bin/sh\necho hi\n" ) ), ProgramKind::Console );

        EXPECT_EQ( programKindOf( std::string_view( "just some notes" ) ), ProgramKind::Unknown );
        EXPECT_EQ( programKindOf( std::string_view() ), ProgramKind::Unknown );
        EXPECT_EQ( programKindOf( std::string_view( "M" ) ), ProgramKind::Unknown );
    }

    TEST( ProgramKind, AProgramOnDiskIsReadForItsHeadAndABundleIsAWindowProgram )
    {
        static int counter = 0;
        const std::filesystem::path folder = std::filesystem::temp_directory_path() / std::format( "mila_program_kind_test_{}", counter++ );
        std::filesystem::remove_all( folder );
        std::filesystem::create_directories( folder / "Hello.app" / "Contents" );

        std::ofstream( folder / "calc.exe", std::ios::binary ) << portableExecutable( 2 );
        std::ofstream( folder / "tool.exe", std::ios::binary ) << portableExecutable( 3 );
        std::ofstream( folder / "notes.txt", std::ios::binary ) << "notes";

        EXPECT_EQ( programKindOf( folder / "calc.exe" ), ProgramKind::Window );
        EXPECT_EQ( programKindOf( folder / "tool.exe" ), ProgramKind::Console );
        EXPECT_EQ( programKindOf( folder / "notes.txt" ), ProgramKind::Unknown );
        EXPECT_EQ( programKindOf( folder / "Hello.app" ), ProgramKind::Window );
        EXPECT_EQ( programKindOf( folder / "missing.exe" ), ProgramKind::Unknown );

        std::error_code ignored;
        std::filesystem::remove_all( folder, ignored );
    }
}
