// The pieces every place of the workspace is built from (AssistantInterface.md 4): a head, a section, a chat's row, a
// figure, and a project's dot of its state.

import { element, button, setIcon } from '../dom.js';
import { whenLabel, plainLine } from '../format.js';

// *Needs you*, one phrase wherever it is said: the Workspace's section, its figure, a project's page and its dot (Todd,
// 2026-12-16: "Please don't make the user think or guess").
export const stateWords = { waiting: 'Needs you', active: 'Active', quiet: 'Quiet' };

// The small words a heading keeps in lower case unless it begins with one.
const minorWords = new Set( [ 'a', 'an', 'the', 'and', 'but', 'or', 'nor', 'for', 'so', 'yet', 'at', 'by', 'in', 'of', 'on',
    'to', 'as', 'per', 'via' ] );

/**
 * A heading in title case (Todd's review, 2026-12-10: "I prefer Titles and Headings to Use proper capitalization rules.
 * For example "Recent Projects", "Recent Chats", "At a Glance""): every word capitalized but the small joining words,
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

    // The active chat: a teal chat icon and its name in the active style (Todd, 2026-12-13: "There must be an active chat
    // indication").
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
 * again (Todd's review, 2026-12-10: "A UI can have explanation if needed but it should be with a small, standard UI item
 * that is universally know by the user to press it", then "The standard is an circle with an "i" for a tooltip"). The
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

// An open explanation closes on a click anywhere else in the window, and on Esc, as a tooltip does (Todd's review,
// 2026-12-10: "A tooltip should close on any UI click not just it's button").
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

/** How many chats and files: *2 chats · 3 files created* (Todd, 2026-12-01: "Made" is a poor term). */
export function countsLine( summary )
{
    const chats = summary.chats.length;

    return chats + ( chats === 1 ? ' chat' : ' chats' ) + ' · ' + summary.made + ( summary.made === 1 ? ' file created' : ' files created' );
}
