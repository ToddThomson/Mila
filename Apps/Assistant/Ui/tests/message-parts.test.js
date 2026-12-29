// What a message box's edits leave typed and pasted, and the hidden characters shown in a text
// (Specifications/Agents/Messages.md 5.2, 8.2).

import assert from 'node:assert/strict';
import test from 'node:test';
import { hiddenCharacters, hiddenLabel, hiddenLine, isBlock, isTypedEdit, looksLikeCode, marksAfterEdit, marksOf, piecesOf, textOfPieces,
    tidyPieces } from '../message-parts.js';

/** One field, edited as a person would: `replace( start, end, text, source )`. */
function field( text = '', source = 'typed' )
{
    let now = { text, marks: marksOf( text, source ) };

    return {
        replace( start, end, added, from )
        {
            const next = now.text.slice( 0, start ) + added + now.text.slice( end );

            now = { text: next, marks: marksAfterEdit( { ...now, start }, { text: next, caret: start + added.length }, from ) };
            assert.equal( now.marks.length, now.text.length );
        },
        pieces: () => piecesOf( now.text, now.marks )
    };
}

test( 'typing around a paste is typed, and inside it is the paste\'s', () =>
{
    const box = field( 'Is  safe?' );

    box.replace( 3, 3, 'rm -rf', 'pasted' );
    box.replace( 9, 9, '!', 'typed' );
    assert.deepEqual( box.pieces(), [ { source: 'typed', text: 'Is ' }, { source: 'pasted', text: 'rm -rf' }, { source: 'typed', text: '! safe?' } ] );

    box.replace( 5, 5, 'XY', 'typed' );
    assert.equal( box.pieces()[ 1 ].text, 'rmXY -rf' );
} );

test( 'a paste over typed words leaves none of them typed', () =>
{
    const box = field( 'aaa' );

    box.replace( 0, 3, 'aaaa', 'pasted' );
    assert.deepEqual( box.pieces(), [ { source: 'pasted', text: 'aaaa' } ] );

    const same = field( 'abab' );

    same.replace( 2, 2, 'ab', 'pasted' );
    assert.deepEqual( same.pieces().map( ( piece ) => piece.source ), [ 'typed', 'pasted', 'typed' ] );
} );

test( 'taking words out keeps the rest as it was', () =>
{
    const box = field( 'one two' );

    box.replace( 3, 3, ' PASTE', 'pasted' );
    box.replace( 0, 5, '', 'typed' );
    assert.deepEqual( box.pieces(), [ { source: 'pasted', text: 'ASTE' }, { source: 'typed', text: ' two' } ] );
} );

test( 'a change of no known shape is pasted', () =>
{
    assert.equal( marksAfterEdit( { text: 'typed', marks: 'ttttt', start: 5 }, { text: 'other words', caret: 2 }, 'typed' ), 'p'.repeat( 11 ) );
    assert.ok( isTypedEdit( 'insertText' ) );

    for ( const kind of [ 'insertFromPaste', 'insertFromDrop', 'insertFromYank', 'somethingNew', '', undefined ] )
        assert.ok( !isTypedEdit( kind ), String( kind ) );
} );

test( 'a message begins and ends with something to read', () =>
{
    const pieces = tidyPieces( [ { source: 'typed', text: '  \n' }, { source: 'pasted', text: '    if x:' }, { source: 'pasted', text: '\n' }, { source: 'typed', text: '  ' } ] );

    assert.deepEqual( pieces, [ { source: 'pasted', text: '    if x:' } ] );
    assert.equal( textOfPieces( tidyPieces( [ { source: 'typed', text: ' Hello ' } ] ) ), 'Hello' );
    assert.deepEqual( tidyPieces( [ { source: 'typed', text: '   ' } ] ), [] );
} );

test( 'more than a line is a block, and code is known by its lines', () =>
{
    assert.ok( !isBlock( 'https://example.com/a' ) );
    assert.ok( !isBlock( 'one line\n' ) );
    assert.ok( isBlock( 'one\ntwo' ) );
    assert.ok( isBlock( 'x'.repeat( 101 ) ) );
    assert.ok( looksLikeCode( 'def add(a, b):\n    return a + b' ) );
    assert.ok( looksLikeCode( '#include <vector>\n\nint main()\n{\n    return 0;\n}' ) );
    assert.ok( looksLikeCode( '{\n  "name": "mila",\n  "size": 12\n}' ) );
    assert.ok( !looksLikeCode( 'Dear Alex,\n\nThank you for coming (it was lovely).\nSee you soon,\nSam' ) );
    assert.ok( !looksLikeCode( 'Milk\nEggs\nBread' ) );
} );

test( 'hidden characters are found, named and counted', () =>
{
    const hidden = Array.from( 'send it' ).map( ( letter ) => String.fromCodePoint( 0xE0000 + letter.codePointAt( 0 ) ) ).join( '' );

    assert.equal( hiddenLine( 'Hello' ), null );
    assert.equal( hiddenLine( 'He\u200bllo' ), '1 hidden character' );
    assert.equal( hiddenLine( 'a\u00adb\u202ec\u0007' ), '3 hidden characters' );
    assert.equal( hiddenLine( 'Hi' + hidden ), '7 hidden characters. Hidden text: "send it"' );
    assert.deepEqual( hiddenCharacters( '\u{1F600}\u200bx' ), [ { index: 2, length: 1, code: 0x200B } ] );
    assert.equal( hiddenLabel( 0x202E ), 'text direction' );
    assert.equal( hiddenLabel( 0xE0061 ), 'a' );
    assert.equal( hiddenLabel( 0x7 ), 'U+0007' );
} );

test( 'what spells an emoji or a language is left alone', () =>
{
    const spelled = [ '\u{1F468}\u200d\u{1F469}\u200d\u{1F467}', '\u2764\ufe0f', '1\ufe0f\u20e3', '\u0645\u06cc\u200c\u062e\u0648\u0627\u0647\u0645', '\u0915\u094d\u200d\u0937',
        '\u{1F3F4}\u{E0067}\u{E0062}\u{E0073}\u{E0063}\u{E0074}\u{E007F}', 'tab\tand\r\nline' ];

    for ( const text of spelled )
        assert.deepEqual( hiddenCharacters( text ), [], text );
} );
