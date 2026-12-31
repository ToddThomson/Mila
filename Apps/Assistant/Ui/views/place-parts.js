// The pieces every place of the workspace is built from (AssistantInterface.md 4): a head, a section, a chat's row, a
// figure, and a project's dot of its state.

import { element, button, setIcon } from '../dom.js';
import { whenLabel, plainLine } from '../format.js';

// *Needs you*, one phrase wherever it is said: the Workspace's section, its figure, a project's page and its dot
// (2026-12-16: nothing for the person to work out).
export const stateWords = { waiting: 'Needs you', active: 'Active', quiet: 'Quiet' };

// The small words a heading keeps in lower case unless it begins with one.
const minorWords = new Set( [ 'a', 'an', 'the', 'and', 'but', 'or', 'nor', 'for', 'so', 'yet', 'at', 'by', 'in', 'of', 'on',
    'to', 'as', 'per', 'via' ] );

/**
 * A heading in title case (review, 2026-12-10: *Recent Projects*, *Recent Chats*,
 * *At a Glance*): every word capitalized but the small joining words,
 * which are capitalized only first. Only the page's own words are headings so; a project's name is the person's.
 */
export function titleCase( text )
{
    return String( text ).split( ' ' ).map( ( word, index ) =>
    {
        if ( word.length === 0 || ( index > 0 && minorWords.has( word.toLowerCase() ) ) )
            return word;

        return word[ 0 ].toUpperCase() + word.slice( 1 );
    } ).join( ' ' );
}

export function head( eyebrow, title )
{
    const made = element( 'div', 'place-head' );
    made.append( element( 'div', 'eyebrow', eyebrow ), element( 'h1', 'place-title', titleCase( title ) ) );

    return made;
}

export function section( title, identifier, aside )
{
    const made = element( 'section', 'section' );
    const top = element( 'div', 'section-head' );

    if ( identifier )
        made.id = identifier;

    top.append( element( 'h2', 'section-title', titleCase( title ) ) );

    if ( aside )
        top.append( aside );

    made.append( top );

    return made;
}

/**
 * A chat as a row: its title, where it is when given, the start of Mila's last reply, and when; marked when it is the
 * chat Mila is active in (AssistantInterface.md 4.7).
 */
export function chatRow( item, now, where, active = false )
{
    const row = button( 'row', null, 'open-conversation' );
    const main = element( 'span', 'row-main' );
    const title = element( 'span', 'row-title', item.title );
    const preview = plainLine( item.reply_start );
    const sub = preview.length > 0 ? preview : 'No reply yet';

    row.dataset.identifier = item.id;

    // The active chat: a teal chat icon and its name in the active style (2026-12-13: the active chat is
    // marked).
    if ( active )
    {
        const icon = element( 'span', 'active-chat-icon' );

        setIcon( icon, 'chats' );
        row.classList.add( 'active-chat' );
        row.prepend( icon );
        title.title = 'Active';
    }

    main.append( title );
    main.append( element( 'span', 'row-sub', where ? where + ' · ' + sub : sub ) );
    row.append( main, element( 'span', 'row-when', whenLabel( item.updated, now ) ) );

    return row;
}

export function figure( value, label, note, action, modifier )
{
    const made = button( modifier ? 'figure ' + modifier : 'figure', null, action.action );

    Object.assign( made.dataset, action.data );
    made.append( element( 'span', 'figure-value', String( value ) ), element( 'span', 'figure-label', label ),
        element( 'span', 'figure-note', note ) );

    return made;
}

/**
 * An explanation the person asks for: the standard small circle with an *i*, which opens @p text beside it and closes
 * again (review, 2026-12-10: an explanation, where needed, behind a small standard control everyone knows to
 * press, the circle with an i). The
 * page explains nothing in text of its own.
 */
export function helpMark( text, label = 'What this is' )
{
    const holder = element( 'details', 'help-mark' );
    const mark = element( 'summary', 'help-mark-button' );

    // The letter in a box of its own, sized within the circle and its border.
    mark.append( element( 'span', 'help-mark-glyph', 'i' ) );
    mark.setAttribute( 'aria-label', label );
    mark.title = label;
    holder.append( mark, element( 'div', 'help-mark-text', text ) );

    return holder;
}

// An open explanation closes on a click anywhere else in the window, and on Esc, as a tooltip does (review,
// 2026-12-10: closed by any click, not only its button).
function closeHelpMarks( keep )
{
    for ( const open of document.querySelectorAll( 'details.help-mark[open]' ) )
    {
        if ( open !== keep )
            open.removeAttribute( 'open' );
    }
}

if ( typeof document !== 'undefined' )
{
    document.addEventListener( 'click', ( event ) => closeHelpMarks( event.target.closest?.( 'details.help-mark' ) ?? null ), true );
    document.addEventListener( 'keydown', ( event ) =>
    {
        if ( event.key === 'Escape' )
            closeHelpMarks( null );
    } );
}

/** A project's state as a dot: amber waiting on the person, teal active, grey quiet (4.1). */
export function stateDot( state )
{
    const dot = element( 'span', 'state-dot ' + state );
    dot.setAttribute( 'aria-hidden', 'true' );

    return dot;
}

/** A project's last fourteen days of work, as a strip of bars. */
export function pulseStrip( pulse )
{
    const strip = element( 'span', 'pulse' );
    const most = Math.max( 1, ...pulse );

    strip.setAttribute( 'aria-hidden', 'true' );

    for ( const count of pulse )
    {
        const bar = element( 'span', count === 0 ? 'pulse-bar none' : 'pulse-bar' );
        bar.style.height = ( count === 0 ? 2 : 4 + Math.round( 12 * count / most ) ) + 'px';
        strip.append( bar );
    }

    return strip;
}

/** How many chats and files: *2 chats · 3 files created* (2026-12-01: in place of *Made*). */
export function countsLine( summary )
{
    const chats = summary.chats.length;

    return chats + ( chats === 1 ? ' chat' : ' chats' ) + ' · ' + summary.made + ( summary.made === 1 ? ' file created' : ' files created' );
}

/** Instructions Mila suggested, with what the person does with them: on the call, the project's page and in the Workspace. */
export function suggestedParts( project )
{
    const suggestion = project.suggested_instructions;
    const choices = element( 'div', 'notice-actions' );

    for ( const [ label, action, look ] of [ [ 'Use instructions', 'instructions-use', 'button primary' ],
        [ 'Decline instructions', 'instructions-decline', 'button quiet' ] ] )
    {
        const choice = button( look, label, action );

        choice.dataset.project = project.id;
        choice.dataset.suggestion = suggestion.id;
        choices.append( choice );
    }

    const parts = [ element( 'p', 'project-instructions-text', suggestion.instructions === '' ? 'No instructions.' : suggestion.instructions ) ];

    if ( suggestion.exposed === true )
        parts.push( element( 'p', 'row-sub', 'Written after reading files or pages' ) );

    return [ ...parts, choices ];
}
