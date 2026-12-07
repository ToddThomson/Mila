// A file or a kept reply, opened from the explorer, a project, a chat or Activity (AssistantInterface.md 4.9): its
// contents in the main view, over the place the person is in, and where it came from in the Properties view on the
// right (Todd's walk 24, 2026-11-30: "the visual rendering of the file ( without editing to begin with ). a RHS
// properties view could show our current view"). Both draw the session's `creation.loaded`; until 2026-11-30 they were
// one drawer over the pane.

import { element, button, iconButton, clear } from '../dom.js';
import { renderMarkdown } from '../markdown.js';
import { folderName, clockLabel, dayLabel } from '../format.js';
import { projectName } from '../state.js';
import { languageOfPath, colouredLines } from '../syntax.js';

const diskWords = {
    same: null,
    changed: 'Changed on disk after Mila last wrote it',
    missing: 'No longer on disk where Mila wrote it'
};

function when( time, now )
{
    if ( typeof time !== 'string' )
        return 'Not recorded';

    return dayLabel( new Date( time ).setHours( 0, 0, 0, 0 ), now ) + ', ' + clockLabel( time );
}

function fact( label, value )
{
    const row = element( 'div', 'made-fact' );
    row.append( element( 'dt', null, label ), element( 'dd', null, value ) );

    return row;
}

/** What the open file is called, before and after it is read. */
export function madeTitle( creation )
{
    const made = creation.loaded?.creation ?? null;
    const path = made !== null && typeof made.path === 'string' ? made.path : creation.request.path;

    return typeof path === 'string' ? folderName( path ) : '';
}

/**
 * A file's lines with their numbers, as a code view shows them, coloured when its name says its language; Markdown is
 * drawn as it reads, or as written when @p source asks for it.
 */
export function contentsOf( loaded, made, path, source = false )
{
    const box = element( 'div', 'file-contents' );
    const text = loaded.content;

    if ( typeof text !== 'string' )
    {
        box.classList.add( 'empty' );
        box.textContent = loaded.disk === 'missing' ? 'The file is not there now.' : 'This file is not shown here.';

        return box;
    }

    if ( loaded.content_kind === 'markdown' && !source )
    {
        const body = element( 'div', 'markdown file-markdown' );
        body.innerHTML = renderMarkdown( text );
        box.append( body );

        return box;
    }

    const code = element( 'div', 'file-code hljs' );
    const coloured = colouredLines( text, languageOfPath( path ) );
    const lines = coloured ?? text.split( /\r?\n/ );

    // A last newline ends the last line; it does not begin another.
    if ( coloured === null && lines.length > 1 && lines[ lines.length - 1 ] === '' )
        lines.pop();

    code.style.setProperty( '--gutter', String( String( lines.length ).length ) + 'ch' );

    for ( const line of lines )
    {
        const row = element( 'div', 'file-line' );

        // An empty line keeps its height; a coloured one is highlight.js's HTML, its text already escaped.
        if ( line.length === 0 )
            row.textContent = '​';
        else if ( coloured !== null )
            row.innerHTML = line;
        else
            row.textContent = line;

        code.append( row );
    }

    box.append( code );

    return box;
}

/**
 * The main view's file: its name and folder, a word when the disk differs from Mila's last write, and its contents; a
 * Markdown file drawn as it reads, with *Source* to see it as written, and a button that shows its Properties, folded
 * until asked for (Todd's walk, 2026-12-07).
 */
export function createFileView( root, actions )
{
    let shown = null;
    let shownFolded = null;

    // The file whose source is shown: a file opened is drawn as it reads.
    let sourceOf = null;

    root.addEventListener( 'click', ( event ) =>
    {
        if ( event.target.closest( '[data-action="close-file"]' ) !== null )
            actions.closeFile();

        if ( event.target.closest( '[data-action="toggle-properties"]' ) !== null )
            actions.foldView( 'properties' );

        if ( event.target.closest( '[data-action="toggle-source"]' ) !== null )
        {
            sourceOf = sourceOf === shown ? null : shown;
            shown = undefined;
            render( actions.getState() );
        }
    } );

    function propertiesFolded()
    {
        const layout = actions.dockLayout();
        const site = layout.views.properties;

        return site === null || site === undefined || layout.sites[ site ].folded;
    }

    function render( state )
    {
        const folded = propertiesFolded();

        if ( state.creation === shown && folded === shownFolded )
            return;

        if ( state.creation !== shown && shown !== undefined )
            sourceOf = null;

        shown = state.creation;
        shownFolded = folded;
        clear( root );

        if ( shown === null )
            return;

        const head = element( 'div', 'file-head' );
        const words = element( 'div', 'file-head-words' );
        const made = shown.loaded?.creation ?? null;
        const eyebrow = made === null ? ( shown.request.type === 'project.file_open' ? 'File' : 'Created' )
            : made.kind === 'root_file' ? 'File' : 'Created by Mila';

        words.append( element( 'div', 'eyebrow', eyebrow ), element( 'h1', 'file-title', madeTitle( shown ) ) );

        if ( made !== null )
            words.append( element( 'div', 'file-path', made.location ?? made.path ) );

        const tools = element( 'div', 'file-head-tools' );
        const source = sourceOf !== null && sourceOf === shown;

        if ( shown.loaded?.content_kind === 'markdown' )
        {
            const toggle = button( 'chip-button quiet file-source', 'Source', 'toggle-source' );

            toggle.setAttribute( 'aria-pressed', source ? 'true' : 'false' );
            tools.append( toggle );
        }

        const properties = iconButton( 'quiet-icon', 'sidebarRight', 'Properties', 'toggle-properties' );

        properties.setAttribute( 'aria-pressed', folded ? 'false' : 'true' );
        tools.append( properties, iconButton( 'quiet-icon', 'close', 'Close (Esc)', 'close-file' ) );
        head.append( words, tools );
        root.append( head );

        if ( shown.problem !== null )
        {
            root.append( element( 'p', 'made-note', shown.problem ) );

            return;
        }

        if ( made === null )
        {
            root.append( element( 'p', 'made-note', 'Reading…' ) );

            return;
        }

        const disk = made.kind === 'file' ? diskWords[ shown.loaded.disk ] ?? null : null;

        if ( disk !== null )
            root.append( element( 'p', 'made-disk', disk ) );

        root.append( contentsOf( shown.loaded, made, made.path ?? shown.request.path, source ) );
    }

    return { render };
}

/** The Properties view: where the open file came from, or, for a file Mila did not write, that it did not. */
export function createPropertiesView( root, actions )
{
    const head = element( 'div', 'explorer-head' );
    const body = element( 'div', 'properties-body' );
    let shown = null;

    head.append( element( 'div', 'explorer-title', 'Properties' ) );
    root.append( head, body );

    root.addEventListener( 'click', ( event ) =>
    {
        const chat = event.target.closest( '[data-action="made-open-chat"]' );

        if ( chat !== null )
            actions.openConversation( chat.dataset.identifier );
    } );

    function origin( state, made, now )
    {
        const out = [];
        const facts = element( 'dl', 'made-facts' );
        const project = projectName( state, made.project );
        const chat = button( 'link', made.title || 'A chat', 'made-open-chat' );
        const chatFact = element( 'div', 'made-fact' );
        const chatValue = element( 'dd' );

        chat.dataset.identifier = made.conversation_id;
        chatValue.append( chat );
        chatFact.append( element( 'dt', null, 'In the chat' ), chatValue );
        facts.append( fact( 'For', project ?? 'No project' ), chatFact );

        facts.append( fact( 'During', made.made.step ?? 'No plan step' ), fact( 'By', 'Mila, with ' + ( made.made.model ?? 'a model not recorded' ) ),
            fact( 'Created', when( made.made.time, now ) ) );

        out.push( element( 'h3', 'made-heading', 'Where it came from' ), facts );
        out.push( element( 'h3', 'made-heading', 'What Mila read first' ) );

        const reads = element( 'ul', 'made-list' );

        if ( made.read_before.length === 0 )
            reads.append( element( 'li', 'empty', 'Nothing' ) );

        for ( const read of made.read_before )
        {
            const line = element( 'li' );
            line.append( element( 'span', null, read.what ), element( 'span', 'made-when', when( read.time, now ) ) );
            reads.append( line );
        }

        out.push( reads );

        const earlier = made.read_before_total - made.read_before.length;

        if ( earlier > 0 )
            out.push( element( 'p', 'made-note', earlier + ( earlier === 1 ? ' read before these' : ' reads before these' ) ) );

        if ( made.exposed )
            out.push( element( 'p', 'made-note', 'You did not write what Mila read here, and it may have shaped what Mila wrote.' ) );

        out.push( element( 'h3', 'made-heading', made.writes.length === 1 ? 'Written once' : 'Every write' ) );

        const writes = element( 'ul', 'made-list' );

        for ( const write of made.writes )
        {
            const line = element( 'li' );
            const what = ( write.tool === 'edit_file' ? 'Changed' : 'Written' ) + ( write.step ? ' · ' + write.step : '' );

            line.append( element( 'span', null, what ), element( 'span', 'made-when', when( write.time, now ) ) );
            writes.append( line );
        }

        out.push( writes );

        return out;
    }

    function render( state )
    {
        if ( state.creation === shown )
            return;

        shown = state.creation;
        clear( body );

        const made = shown?.loaded?.creation ?? null;

        if ( made === null )
            return;

        const now = new Date();
        const facts = element( 'dl', 'made-facts' );

        facts.append( fact( 'Name', madeTitle( shown ) ), fact( 'Location', made.location ?? made.path ) );

        if ( made.kind === 'file' )
            facts.append( fact( 'On disk', diskWords[ shown.loaded.disk ] ?? 'As Mila last wrote it' ) );

        body.append( element( 'h3', 'made-heading', 'File' ), facts );

        if ( made.kind === 'root_file' )
        {
            body.append( element( 'p', 'made-note', 'Mila did not write this file.' ) );

            return;
        }

        body.append( ...origin( state, made, now ) );
    }

    return { render };
}
