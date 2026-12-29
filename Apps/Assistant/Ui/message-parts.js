// A message as the person makes it: pieces of text, each typed or pasted, and what is hidden in them
// (Specifications/Agents/Messages.md 5.2, 8.2). Only typed words direct Mila, so every edit of a kind the page does not
// know counts as pasted.

const typedEdits = new Set( [ 'insertText', 'insertLineBreak', 'insertParagraph', 'insertCompositionText',
    'insertFromComposition', 'insertReplacementText', 'insertTranspose' ] );

export function isTypedEdit( inputType )
{
    return typedEdits.has( inputType );
}

// One mark for each of the text's UTF-16 units: t, typed, or p, pasted.
const typedMark = 't';
const pastedMark = 'p';

export function marksOf( text, source )
{
    return ( source === 'typed' ? typedMark : pastedMark ).repeat( text.length );
}

/**
 * The marks after one edit of a text field: what stayed keeps its own, and what came in takes the edit's. Words typed
 * inside a paste stay the paste's.
 *
 * @param before.text, before.marks, before.start The field as the edit began, and where its selection began.
 * @param after.text, after.caret The field after it.
 */
export function marksAfterEdit( before, after, source )
{
    const tail = after.text.length - after.caret;
    const tailKept = tail <= before.text.length && before.text.endsWith( after.text.slice( after.caret ) );

    // Not the shape of one edit at the caret, so nothing in it can be shown to be typed.
    if ( !tailKept )
        return marksOf( after.text, 'pasted' );

    const limit = Math.min( before.start, after.caret, before.text.length - tail );
    let head = 0;

    while ( head < limit && before.text[ head ] === after.text[ head ] )
        head = head + 1;

    const inserted = after.caret - head;
    const kept = before.marks.slice( before.text.length - tail );
    const inside = head > 0 && kept.length > 0 && before.marks[ head - 1 ] === pastedMark && kept[ 0 ] === pastedMark;
    const mark = source === 'typed' && !inside ? typedMark : pastedMark;

    return before.marks.slice( 0, head ) + mark.repeat( inserted ) + kept;
}

/** The text's pieces in order, each with its source. */
export function piecesOf( text, marks )
{
    const pieces = [];

    for ( let start = 0; start < text.length; )
    {
        let end = start + 1;

        while ( end < text.length && marks[ end ] === marks[ start ] )
            end = end + 1;

        pieces.push( { source: marks[ start ] === typedMark ? 'typed' : 'pasted', text: text.slice( start, end ) } );
        start = end;
    }

    return pieces;
}

/** Pieces of one source beside each other are one, and the message begins and ends with something to read. */
export function tidyPieces( pieces )
{
    const joined = [];

    for ( const piece of pieces )
    {
        const last = joined.at( -1 );

        if ( last !== undefined && last.source === piece.source )
            last.text = last.text + piece.text;
        else if ( piece.text.length > 0 )
            joined.push( { ...piece } );
    }

    while ( joined.length > 0 && joined[ 0 ].text.trim().length === 0 )
        joined.shift();

    while ( joined.length > 0 && joined.at( -1 ).text.trim().length === 0 )
        joined.pop();

    // A paste keeps the spaces it came with: code begins with its indent.
    if ( joined.length > 0 && joined[ 0 ].source === 'typed' )
        joined[ 0 ].text = joined[ 0 ].text.trimStart();

    if ( joined.length > 0 )
        joined.at( -1 ).text = joined.at( -1 ).text.trimEnd();

    return joined;
}

export function textOfPieces( pieces )
{
    return pieces.map( ( piece ) => piece.text ).join( '' );
}

/** More than a line is a block of its own; less stands in the sentence. */
export function isBlock( text )
{
    return text.length > 100 || /[\r\n]/.test( text.trim() );
}

const codeLine = /[;{}]\s*$|^\s*(#include|import |from \S+ import|def |class |function |const |let |var |return\b|if ?\(|for ?\(|while ?\(|public |private |template ?<|using |namespace |<\/?[a-z][^>]*>|\$ |SELECT |INSERT |@\w+|\/\/|\/\*|\*\/)|=>|->\w|::\w|\w\(.*\)\s*[:;{]?\s*$|^\s*[\w.\-[\]"']+\s*[:=]\s*["'\d[{]/;

/** A guess, by its lines, that a paste is code. A wrong one changes the lettering and nothing else. */
export function looksLikeCode( text )
{
    const lines = text.split( /\r\n|\r|\n/ ).filter( ( line ) => line.trim().length > 0 );

    if ( lines.length < 2 )
        return false;

    const like = lines.filter( ( line ) => codeLine.test( line ) ).length;

    return like * 2 >= lines.length;
}

// ---- Hidden characters -----------------------------------------------------------------------
// The same characters the library writes out for the model (Conversation.Content.ixx, withHiddenWrittenOut), so the person
// sees a mark for each one the model reads as a code.

function within( code, first, last )
{
    return code >= first && code <= last;
}

function isVariationSelector( code )
{
    return within( code, 0xFE00, 0xFE0F ) || within( code, 0xE0100, 0xE01EF );
}

function isTag( code )
{
    return within( code, 0xE0020, 0xE007F );
}

function isJoinedScript( code )
{
    return ( within( code, 0x0600, 0x08FF ) && code !== 0x061C ) || within( code, 0x0900, 0x0DFF ) || within( code, 0x0F00, 0x109F )
        || ( within( code, 0x1780, 0x17FF ) && !within( code, 0x17B4, 0x17B5 ) ) || within( code, 0x1820, 0x18AF )
        || within( code, 0xFB50, 0xFDCF ) || within( code, 0xFE70, 0xFEFC );
}

function isPictograph( code )
{
    return code === 0xA9 || code === 0xAE || within( code, 0x203C, 0x2049 ) || within( code, 0x2122, 0x2139 )
        || within( code, 0x2190, 0x27BF ) || within( code, 0x2900, 0x2BFF ) || within( code, 0x3030, 0x303D )
        || within( code, 0x3297, 0x3299 ) || within( code, 0x1F000, 0x1FAFF );
}

function isIdeograph( code )
{
    return within( code, 0x3400, 0x9FFF ) || within( code, 0xF900, 0xFAFF ) || within( code, 0x20000, 0x3FFFF );
}

function isHidden( code )
{
    const control = ( code < 0x20 && code !== 0x09 && code !== 0x0A && code !== 0x0D ) || within( code, 0x7F, 0x9F );
    const blank = code === 0xAD || code === 0x034F || code === 0x061C || within( code, 0x115F, 0x1160 )
        || within( code, 0x17B4, 0x17B5 ) || within( code, 0x180B, 0x180F ) || within( code, 0x200B, 0x200F )
        || within( code, 0x202A, 0x202E ) || within( code, 0x2060, 0x206F ) || code === 0x2800 || code === 0x3164
        || code === 0xFEFF || code === 0xFFA0 || within( code, 0xFFF0, 0xFFFB ) || within( code, 0x1BCA0, 0x1BCA3 )
        || within( code, 0x1D173, 0x1D17A ) || isVariationSelector( code );
    const withoutMeaning = within( code, 0xE000, 0xF8FF ) || within( code, 0xFDD0, 0xFDEF ) || ( code & 0xFFFE ) === 0xFFFE
        || within( code, 0xD800, 0xDFFF ) || code >= 0x40000;

    return control || blank || withoutMeaning;
}

function isRegionFlag( codes, at )
{
    let first = at;

    while ( first > 0 && isTag( codes[ first ] ) )
        first = first - 1;

    let end = first + 1;

    while ( end < codes.length && ( within( codes[ end ], 0xE0030, 0xE0039 ) || within( codes[ end ], 0xE0061, 0xE007A ) ) )
        end = end + 1;

    const letters = end - first - 1;

    return codes[ first ] === 0x1F3F4 && letters >= 3 && letters <= 6 && codes[ end ] === 0xE007F && at <= end;
}

function isSpelling( codes, at )
{
    const code = codes[ at ];
    const before = at > 0 ? codes[ at - 1 ] : 0;
    const after = at + 1 < codes.length ? codes[ at + 1 ] : 0;
    const afterEmoji = isPictograph( before ) || ( before === 0xFE0F && at > 1 && isPictograph( codes[ at - 2 ] ) );

    if ( code === 0x200D && afterEmoji && isPictograph( after ) )
        return true;

    if ( code === 0x200C || code === 0x200D )
        return isJoinedScript( before ) && !isHidden( before );

    if ( within( code, 0x180B, 0x180F ) )
        return within( before, 0x1820, 0x18AF );

    if ( within( code, 0xFE0E, 0xFE0F ) )
        return isPictograph( before ) || ( ( within( before, 0x30, 0x39 ) || before === 0x23 || before === 0x2A ) && after === 0x20E3 );

    if ( isVariationSelector( code ) )
        return isIdeograph( before );

    if ( within( code, 0x115F, 0x1160 ) )
        return [ before, after ].some( ( other ) => within( other, 0x1100, 0x11FF ) && !isHidden( other ) );

    return isTag( code ) && isRegionFlag( codes, at );
}

/** Each hidden character of a text: where it stands, how many units it takes, and its code. */
export function hiddenCharacters( text )
{
    const characters = Array.from( text );
    const codes = characters.map( ( character ) => character.codePointAt( 0 ) );
    const hidden = [];
    let index = 0;

    for ( let at = 0; at < codes.length; at = at + 1 )
    {
        if ( isHidden( codes[ at ] ) && !isSpelling( codes, at ) )
            hidden.push( { index, length: characters[ at ].length, code: codes[ at ] } );

        index = index + characters[ at ].length;
    }

    return hidden;
}

const names = new Map( [ [ 0xAD, 'soft hyphen' ], [ 0x200B, 'zero-width space' ], [ 0x200C, 'zero-width' ], [ 0x200D, 'zero-width' ],
    [ 0x2060, 'zero-width' ], [ 0xFEFF, 'zero-width' ] ] );

/** What a hidden character's label says: its name where it has a plain one, the direction it turns text, or its code. */
export function hiddenLabel( code )
{
    if ( isTag( code ) )
        return String.fromCodePoint( code - 0xE0000 );

    if ( names.has( code ) )
        return names.get( code );

    if ( code === 0x061C || within( code, 0x200E, 0x200F ) || within( code, 0x202A, 0x202E ) || within( code, 0x2066, 0x2069 ) )
        return 'text direction';

    return 'U+' + code.toString( 16 ).toUpperCase().padStart( 4, '0' );
}

/** The line over a text that hides something, or null: how many, and the sentence written in the invisible alphabet. */
export function hiddenLine( text )
{
    const hidden = hiddenCharacters( text );

    if ( hidden.length === 0 )
        return null;

    const sentence = hidden.filter( ( character ) => within( character.code, 0xE0020, 0xE007E ) )
        .map( ( character ) => String.fromCodePoint( character.code - 0xE0000 ) ).join( '' );
    const count = hidden.length === 1 ? '1 hidden character' : hidden.length + ' hidden characters';

    return sentence.trim().length === 0 ? count : count + '. Hidden text: "' + sentence + '"';
}
