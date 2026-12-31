/**
 * @file SoughtWords.cpp
 * @brief How the words of a search match a text (AssistantWhatTheModelIsTold.md 5.3).
 */

#include <gtest/gtest.h>
#include <string>
#include <string_view>
#include <vector>

import Assistant.SoughtWords;
import Assistant.WordsFound;

namespace Mila::Tests::Apps::Assistant
{
    using namespace Mila::Assistant;

    namespace
    {
        bool asTyped( std::string_view words, std::string_view text )
        {
            return SoughtWords( words ).in( text ).as_typed == 1u;
        }

        bool asForm( std::string_view words, std::string_view text )
        {
            const WordsFound found = SoughtWords( words ).in( text );

            return found.as_form == 1u && found.as_typed == 0u;
        }

        bool absent( std::string_view words, std::string_view text )
        {
            return SoughtWords( words ).in( text ).held() == 0u;
        }
    }

    TEST( SoughtWordsTest, CaseAndAccentsMakeNoDifference )
    {
        EXPECT_TRUE( asTyped( "Hinge", "a HINGE for the door" ) );
        EXPECT_TRUE( asTyped( "resume", "my r\xC3\xA9sum\xC3\xA9 is here" ) );
        EXPECT_TRUE( asTyped( "M\xC3\xBCnchen", "Munchen in May" ) );

        // The same letter written as one character and as a letter with its accent after it.
        EXPECT_TRUE( asTyped( "cafe", "the cafe\xCC\x81 opens" ) );
        EXPECT_TRUE( asTyped( "\xD0\x9C\xD0\x9E\xD0\xA1\xD0\x9A\xD0\x92\xD0\x90", "\xD0\xBC\xD0\xBE\xD1\x81\xD0\xBA\xD0\xB2\xD0\xB0" ) );
    }

    TEST( SoughtWordsTest, FormsOfAWordFindEachOtherBothWays )
    {
        EXPECT_TRUE( asForm( "hinge", "two hinges" ) );
        EXPECT_TRUE( asForm( "hinges", "one hinge" ) );
        EXPECT_TRUE( asForm( "cars", "a car" ) );
        EXPECT_TRUE( asForm( "planted", "a plant" ) );

        EXPECT_EQ( SoughtWords( "hinges" ).in( "One Hinge, two" ).forms.front(), "Hinge" ) << "as it is written there";
    }

    // It is a rule about letters: what these leave is another word, or too little of one.
    TEST( SoughtWordsTest, WhatIsNoFormIsNotFound )
    {
        EXPECT_TRUE( absent( "art", "a cart" ) );
        EXPECT_TRUE( absent( "batteries", "a battery" ) );
        EXPECT_TRUE( absent( "mice", "a mouse" ) );
        EXPECT_TRUE( absent( "careful", "the car" ) );
        EXPECT_TRUE( absent( "planting", "a pla" ) );
    }

    TEST( SoughtWordsTest, ANumberAndAShortWordAreFoundOnlyAsTyped )
    {
        EXPECT_TRUE( asTyped( "182", "it was 182.40" ) );
        EXPECT_TRUE( absent( "182", "it was 1825" ) );
        EXPECT_TRUE( absent( "2026", "in 202" ) );
        EXPECT_TRUE( absent( "ox", "an oxygen tank" ) );
        EXPECT_TRUE( asTyped( "ox", "an Ox" ) );
    }

    TEST( SoughtWordsTest, WritingWithNoSpacesIsFoundWhereverItStands )
    {
        // "Tokyo" in "I went to Tokyo Tower", and its characters apart.
        EXPECT_TRUE( asTyped( "\xE6\x9D\xB1\xE4\xBA\xAC", "\xE7\xA7\x81\xE3\x81\xAF\xE6\x9D\xB1\xE4\xBA\xAC\xE5\xA1\x94" ) );
        EXPECT_TRUE( absent( "\xE6\x9D\xB1\xE4\xBA\xAC", "\xE4\xBA\xAC\xE6\x9D\xB1" ) );
    }

    TEST( SoughtWordsTest, CommonWordsAreLeftOutUnlessThereAreNoOthers )
    {
        EXPECT_EQ( SoughtWords( "the invoice from June" ).typed(), ( std::vector<std::string>{ "invoice", "June" } ) );
        EXPECT_EQ( SoughtWords( "to the" ).typed(), ( std::vector<std::string>{ "to", "the" } ) );
        EXPECT_EQ( SoughtWords( "Sam's shed shed" ).typed(), ( std::vector<std::string>{ "Sam", "shed" } ) );
        EXPECT_TRUE( SoughtWords( "" ).typed().empty() );
    }

    TEST( SoughtWordsTest, TheFirstPlaceIsTheWordAsTypedBeforeAnyOtherForm )
    {
        const WordsFound found = SoughtWords( "hinge" ).in( "hinges and a hinge" );

        EXPECT_EQ( found.as_typed, 1u );
        EXPECT_EQ( found.first, 13u );
        EXPECT_EQ( SoughtWords( "hinge" ).in( "some hinges" ).first, 5u );
    }

    TEST( SoughtWordsTest, WordsPastTheMostAreNotLookedFor )
    {
        std::string many;

        for ( int index = 100; index < 160; ++index )
        {
            many += std::to_string( index ) + " ";
        }

        const SoughtWords words( many );

        EXPECT_EQ( words.typed().size(), SoughtWords::kMost );
        EXPECT_EQ( words.in( many ).as_typed, 0xFFFFFFFFu );
    }

    TEST( SoughtWordsTest, TextThatIsNotUtf8IsReadWithoutFailing )
    {
        EXPECT_TRUE( asTyped( "shed", "\xFF\xC3 shed \xE6\x9D" ) );
    }
}
