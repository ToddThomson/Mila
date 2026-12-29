// Text the person brought in, drawn apart from what they typed, with its hidden characters shown where they stand
// (Specifications/Agents/Messages.md 8.2). Set as text, never as HTML.

import { element } from '../dom.js';
import { colouredHtml, guessedLanguage } from '../syntax.js';
import { hiddenCharacters, hiddenLabel, hiddenLine, isBlock, looksLikeCode } from '../message-parts.js';

/** A text's words, with a small label at each hidden character. */
export function appendText( target, text )
{
    let position = 0;

    for ( const character of hiddenCharacters( text ) )
    {
        if ( character.index > position )
            target.append( text.slice( position, character.index ) );

        const label = element( 'span', 'hidden-character', hiddenLabel( character.code ) );

        label.title = 'U+' + character.code.toString( 16 ).toUpperCase().padStart( 4, '0' );
        target.append( label );
        position = character.index + character.length;
    }

    target.append( text.slice( position ) );
}

/** One piece of a message as its bubble shows it: typed words as they are, a few pasted ones tinted, more in a block. */
export function appendPiece( target, piece )
{
    if ( piece.source === 'typed' )
    {
        appendText( target, piece.text );

        return;
    }

    const line = hiddenLine( piece.text );

    if ( !isBlock( piece.text ) )
    {
        const words = element( 'span', 'pasted-words' );

        appendText( words, piece.text );
        words.title = line === null ? 'Pasted' : line;
        target.append( words );

        return;
    }

    const code = looksLikeCode( piece.text );
    const block = element( 'div', 'pasted-block' );
    const words = element( code ? 'pre' : 'div', code ? 'pasted-code hljs' : 'pasted-text' );

    block.append( element( 'div', 'pasted-head', code ? 'Pasted code' : 'Pasted' ) );

    if ( line !== null )
        block.append( element( 'div', 'hidden-line', line ) );

    // Colouring escapes the text itself; one with something hidden in it is shown plain, so its labels stand in it.
    const coloured = code && line === null ? colouredHtml( piece.text, guessedLanguage( piece.text ) ) : null;

    if ( coloured === null )
        appendText( words, piece.text );
    else
        words.innerHTML = coloured;

    block.append( words );
    target.append( block );
}
