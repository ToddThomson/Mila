// All projects and a project (AssistantInterface.md 4.4, 4.5), drawn into the places' pane from the session's records.
// The places view owns the pane, its clicks and the rows' menus; this draws what a project's places show.

import { element, button, iconButton } from '../dom.js';
import { matchingProjects, projectFilters, projectSummaries, currentProject, madeInProject, projectNextAction, projectHolder, projectsWithin,
    placesForProject, previewedProject, activeChatId, projectApp } from '../state.js';
import { whenLabel, folderName, activityText, dayLabel, clockLabel } from '../format.js';
import { head, section, figure, stateDot, stateWords, pulseStrip, countsLine, chatRow, helpMark } from './place-parts.js';

const filterWords = { all: 'All', waiting: 'Waiting on you', active: 'Active', quiet: 'Quiet' };
const sortWords = { recent: 'Most recent', name: 'By name' };

const diskNotes = { changed: 'Changed on disk since', missing: 'No longer on disk' };

/** One file a project's chats made (4.5, 4.9), by its name, with its chat and when; it opens the file. */
export function madeRow( made, now )
{
    const row = button( 'row', null, 'open-creation' );
    const main = element( 'span', 'row-main' );
    const title = folderName( made.path );
    const parts = [ made.tool === 'edit_file' ? 'Changed by Mila' : 'Written by Mila', 'in ' + made.item.title ];
    const note = diskNotes[ made.disk ] ?? null;

    if ( note !== null )
        parts.push( note );

    row.dataset.identifier = made.item.id;
    row.dataset.path = made.path;
    row.title = made.path;

    main.append( element( 'span', 'row-title', title ), element( 'span', note === null ? 'row-sub' : 'row-sub made-changed', parts.join( ' · ' ) ) );
    row.append( main, element( 'span', 'row-when', whenLabel( made.time ?? made.item.updated, now ) ) );

    return row;
}

/** The latest thing that happened in a project, as one line, or when it was made. */
function latestLine( summary, now )
{
    if ( summary.latest !== null )
        return activityText( projectEvent( summary.latest, summary.project ) ) + ' · ' + whenLabel( summary.latest.time, now );

    return 'Made ' + whenLabel( summary.project.created, now );
}

/** One of the session's events as Activity's entries are, its projects named as they are now. */
function projectEvent( recorded, project )
{
    const name = ( id ) => ( id === project.id ? project.name : null );

    return { kind: 'project', recorded, to: name( recorded.project ), from: name( recorded.from ) };
}

// A row of the projects' selector previews its project on a click and opens it on a double click
// (AssistantWorkspaceNodes.md 5.1).
function projectRow( summary, now, state )
{
    const row = button( 'row project-row', null, 'preview-project' );
    const main = element( 'span', 'row-main' );
    const purpose = summary.project.purpose ? summary.project.purpose : 'No purpose written';
    const holder = projectHolder( state, summary.project.id );
    const within = holder === null ? '' : 'Within ' + holder.name + ' · ';

    row.dataset.project = summary.project.id;
    main.append( element( 'span', 'row-title', summary.project.name ),
        element( 'span', 'row-sub', within + purpose + ' · ' + latestLine( summary, now ) ) );
    row.append( stateDot( summary.state ), main, element( 'span', 'row-when', countsLine( summary ) ) );

    return row;
}

/** A project as the overview's card (4.3): name, purpose, state, its last fourteen days, its latest event and counts. */
export function projectCard( summary, now )
{
    const card = button( 'project-card', null, 'open-project' );
    const top = element( 'span', 'project-card-top' );

    card.dataset.project = summary.project.id;
    top.append( stateDot( summary.state ), element( 'span', 'project-card-name', summary.project.name ),
        element( 'span', 'project-card-state', stateWords[ summary.state ] ) );
    card.append( top, element( 'span', 'project-card-purpose', summary.project.purpose ? summary.project.purpose : 'No purpose written' ),
        pulseStrip( summary.pulse ), element( 'span', 'project-card-latest', latestLine( summary, now ) ),
        element( 'span', 'project-card-counts', countsLine( summary ) ) );

    return card;
}

/** All projects (4.4): a search, a filter, a sort, and a row each. */
export function renderProjects( root, state, local, now, search )
{
    const tools = element( 'div', 'tools' );

    if ( search.value !== local.projectQuery )
        search.value = local.projectQuery;

    tools.append( search );

    for ( const filter of projectFilters )
    {
        const chip = button( 'filter', filterWords[ filter ], 'project-filter' );
        chip.dataset.filter = filter;
        chip.setAttribute( 'aria-pressed', local.projectFilter === filter ? 'true' : 'false' );
        tools.append( chip );
    }

    for ( const sort of Object.keys( sortWords ) )
    {
        const chip = button( 'filter', sortWords[ sort ], 'project-sort' );
        chip.dataset.sort = sort;
        chip.setAttribute( 'aria-pressed', local.projectSort === sort ? 'true' : 'false' );
        tools.append( chip );
    }

    const create = button( 'button', 'New project', 'new-project' );
    const top = head( 'Workspace', 'Projects' );
    const list = element( 'div', 'rows' );
    const shown = matchingProjects( state, local.projectQuery, local.projectFilter, local.projectSort );

    top.append( create );

    if ( shown.length === 0 )
        list.append( element( 'div', 'empty', state.projects.length === 0 ? 'No projects yet.' : 'No project matches.' ) );
    else
        list.append( ...shown.map( ( summary ) => projectRow( summary, now, state ) ) );

    root.append( top, tools, list );
}

function editor( kind, value, label, multiline )
{
    const input = element( multiline ? 'textarea' : 'input', 'rename-input project-edit' );

    input.value = value;
    input.dataset.edit = kind;
    input.setAttribute( 'aria-label', label );

    if ( multiline )
        input.rows = 2;

    return input;
}

function projectMenu( project )
{
    const menu = element( 'div', 'row-menu menu project-menu' );

    for ( const [ label, action ] of [ [ 'Rename', 'project-rename' ], [ 'Change what it is for', 'project-purpose' ] ] )
    {
        const item = button( 'menu-item', label, action );
        item.dataset.project = project.id;
        menu.append( item );
    }

    const remove = button( 'menu-item danger', 'Delete project', 'project-delete' );
    remove.dataset.project = project.id;
    menu.append( remove );

    return menu;
}

/** Deleting asks (11, carried 6): its chats kept in no project by default, its folders never touched. */
function deleteQuestion( project )
{
    const holder = element( 'div', 'notice-card project-confirm' );
    const choices = element( 'div', 'notice-actions' );
    const keep = button( 'button', 'Delete, keep its chats', 'project-delete-keep' );
    const all = button( 'button danger', 'Delete it and its chats', 'project-delete-all' );

    keep.dataset.project = project.id;
    all.dataset.project = project.id;
    choices.append( keep, all, button( 'button quiet', 'Cancel', 'project-delete-cancel' ) );
    holder.append( element( 'div', 'notice-title', 'Delete “' + project.name + '”?' ),
        element( 'div', 'notice-text', 'Its folder and the files in it are not touched. Kept chats move out of the project.' ),
        choices );

    return holder;
}

/**
 * The project's folder (AssistantProjects.md 2.1): its name and path, what Mila may do there, and, while it is the
 * folder Mila made for it, Change folder.
 */
export function rootRow( project, root )
{
    const row = element( 'div', 'reach-row' );
    const main = element( 'div', 'reach-main' );
    const access = element( 'select', 'folder-access' );

    for ( const [ value, label ] of [ [ 'read', 'Read' ], [ 'read_write', 'Read and write' ] ] )
    {
        const option = element( 'option', null, label );
        option.value = value;
        option.selected = root.access === value;
        access.append( option );
    }

    access.dataset.project = project.id;
    access.setAttribute( 'aria-label', 'What Mila may do in ' + root.path );
    main.append( element( 'div', 'reach-title', folderName( root.path ) ), element( 'div', 'row-sub reach-note', root.path ) );
    main.title = root.path;
    row.append( main, access );

    if ( root.made === true )
    {
        const change = button( 'button quiet', 'Change folder…', 'project-change-folder' );

        change.dataset.project = project.id;
        change.setAttribute( 'aria-label', 'Choose another folder for ' + project.name );
        row.append( change );
    }

    return row;
}

/** Where a note came from: the chat it was written in, by its title as it is now, and when; and whether it was edited. */
function noteSource( state, note, now )
{
    const chatId = note.source?.ref?.conversation ?? null;
    const chat = state.conversations.find( ( item ) => item.id === chatId );
    const parts = [ chat === undefined ? 'From a chat no longer stored' : 'From “' + chat.title + '”', whenLabel( note.made, now ) ];

    if ( typeof note.edited === 'string' )
        parts.push( 'edited by you' );

    return parts.join( ' · ' );
}

function noteQuestions( note )
{
    const questions = Array.isArray( note.questions ) ? note.questions : [];

    if ( questions.length === 0 )
        return null;

    const list = element( 'ul', 'note-questions' );
    list.append( ...questions.map( ( question ) => element( 'li', null, question ) ) );

    return list;
}

/** The person's own edit of the note: its summary, its questions one a line, and its next step. */
function noteEditor( note )
{
    const form = element( 'div', 'note-editor' );
    const summary = element( 'textarea', 'project-edit note-field' );
    const questions = element( 'textarea', 'project-edit note-field' );
    const next = element( 'input', 'project-edit note-field' );
    const choices = element( 'div', 'notice-actions' );

    summary.value = note?.summary ?? '';
    summary.rows = 4;
    summary.dataset.field = 'summary';
    summary.setAttribute( 'aria-label', 'What Mila understands' );
    questions.value = Array.isArray( note?.questions ) ? note.questions.join( '\n' ) : '';
    questions.rows = 3;
    questions.dataset.field = 'questions';
    questions.setAttribute( 'aria-label', 'Open questions, one a line' );
    next.value = note?.next ?? '';
    next.dataset.field = 'next';
    next.setAttribute( 'aria-label', 'Next' );
    choices.append( button( 'button primary', 'Save', 'understanding-save' ), button( 'button quiet', 'Cancel', 'understanding-cancel' ) );
    form.append( summary, element( 'label', 'note-label', 'Open questions' ), questions,
        element( 'label', 'note-label', 'Next' ), next, choices );

    return form;
}

/**
 * What Mila understands of the project, as plain lines under its purpose: the note's summary, its open questions and
 * its next step, where it came from, and *Edit* and *Clear* where @p editable. No heading and nothing at all without a
 * note (Todd's review, 2026-12-10: the heading's words were the fluff, not the note). Null when there is none.
 */
function noteLines( state, local, project, now, editable )
{
    const note = project.understanding ?? null;

    if ( note === null )
        return null;

    const block = element( 'div', 'project-note' );

    if ( editable && local.editing === 'understanding' )
    {
        block.append( noteEditor( note ) );

        return block;
    }

    block.append( element( 'p', 'note-summary', note.summary ?? '' ) );

    const questions = noteQuestions( note );

    if ( questions !== null )
        block.append( questions );

    if ( note.next )
        block.append( element( 'p', 'note-next', note.next ) );

    const source = element( 'div', 'row-sub project-note-source', noteSource( state, note, now ) );

    if ( editable )
    {
        const remove = button( 'link', 'Clear', 'understanding-clear' );

        remove.dataset.project = project.id;
        source.append( ' · ', button( 'link', 'Edit', 'understanding-edit' ), ' · ', remove );
    }

    block.append( source );

    return block;
}

/** What the person acts on (4.5): a note waiting for them in full, with where it came from (5.6), and their instructions. */
function summaryOf( state, local, project, now )
{
    const parts = [];
    const waiting = project.waiting ?? null;

    if ( waiting !== null )
    {
        const card = element( 'div', 'notice-card waiting note-waiting' );
        const choices = element( 'div', 'notice-actions' );
        const accept = button( 'button primary', 'Accept', 'note-accept' );
        const decline = button( 'button quiet', 'Decline', 'note-decline' );

        for ( const choice of [ accept, decline ] )
        {
            choice.dataset.project = project.id;
            choice.dataset.note = waiting.id;
        }

        choices.append( accept, decline );
        card.append( element( 'div', 'notice-kind', 'Waiting for you' ),
            element( 'div', 'notice-title', 'A note written in a chat that read from outside' ),
            element( 'p', 'note-summary', waiting.summary ?? '' ) );

        const questions = noteQuestions( waiting );

        if ( questions !== null )
            card.append( questions );

        if ( waiting.next )
            card.append( element( 'p', 'note-next', 'Next: ' + waiting.next ) );

        card.append( element( 'div', 'notice-text', noteSource( state, waiting, now ) ), choices );

        const waitingSection = section( 'Waiting for you', 'project-waiting', null );

        waitingSection.append( card );
        parts.push( waitingSection );
    }

    const instructions = section( 'Instructions', 'project-instructions',
        local.editing === 'instructions' ? null : button( 'link', project.instructions ? 'Edit' : 'Write instructions', 'project-instructions' ) );

    if ( local.editing === 'instructions' )
        instructions.append( editor( 'instructions', project.instructions ?? '', 'Instructions for Mila in this project', true ) );
    else
        instructions.append( element( 'p', project.instructions ? 'project-instructions-text' : 'empty',
            project.instructions ? project.instructions : 'None yet.' ) );

    parts.push( instructions );

    return parts;
}

/** The one action a stopped plan or a reply cut short asks of the person, from the app's records, or null. */
function nextActionButton( state, project )
{
    const action = projectNextAction( state, project.id );

    if ( action === null )
        return null;

    const act = button( 'button', action.label, action.action );

    act.dataset.identifier = action.identifier;

    return act;
}

/**
 * What holds the project (AssistantWorkspaceNodes.md 5): the Workspace or another project, chosen from those that do not
 * sit within this one.
 */
function withinOf( state, project )
{
    // *Parent*, the person's word for it -- not *Parent project*, since a top-level project's parent is the Workspace --
    // and what it means behind the i, never in a line on the page (Todd's review, 2026-12-10).
    const holder = section( 'Parent', 'project-within', null );

    holder.querySelector( '.section-title' )?.append( helpMark( 'The project or the Workspace that holds this project. '
        + 'A parent project shows the projects it holds among its own.', 'About Parent' ) );
    const row = element( 'div', 'reach-row' );
    const main = element( 'div', 'reach-main' );
    const choice = element( 'select', 'project-within-choice' );
    const current = projectHolder( state, project.id )?.id ?? '';
    const options = [ [ '', 'The Workspace' ], ...placesForProject( state, project.id ).map( ( other ) => [ other.id, other.name ] ) ];

    for ( const [ value, label ] of options )
    {
        const option = element( 'option', null, label );
        option.value = value;
        option.selected = value === current;
        choice.append( option );
    }

    choice.dataset.project = project.id;
    choice.setAttribute( 'aria-label', 'Parent of ' + project.name );
    main.append( element( 'div', 'reach-title', current === '' ? 'The Workspace' : projectHolder( state, project.id ).name ) );
    row.append( main, choice );
    holder.append( row );

    return holder;
}

/** A project within this one, by its name and purpose; it opens that project. */
function heldRow( project )
{
    const row = button( 'row project-row', null, 'open-project' );
    const main = element( 'span', 'row-main' );

    row.dataset.project = project.id;
    main.append( element( 'span', 'row-title', project.name ),
        element( 'span', 'row-sub', project.purpose ? project.purpose : 'No purpose written' ) );
    row.append( main );

    return row;
}

const previewSessions = 5;

/**
 * A project previewed from the Workspace Explorer or a selector (AssistantWorkspaceNodes.md 5.1): enough to know it is
 * the one wanted before going in -- where it sits, what it is for, its state, what Mila understands of it and what is
 * next, the projects within it and its latest sessions -- and *Open project*. Nothing is edited here.
 */
export function renderProjectPreview( root, state, now )
{
    const project = previewedProject( state );

    if ( project === null )
        return;

    const summary = projectSummaries( state, now ).find( ( candidate ) => candidate.project.id === project.id );
    const top = element( 'div', 'place-head project-head' );
    const titleRow = element( 'div', 'project-title-row' );
    const holders = [];

    for ( let holder = projectHolder( state, project.id ); holder !== null && !holders.includes( holder ); holder = projectHolder( state, holder.id ) )
        holders.unshift( holder );

    // Nothing opens a project (Todd, 2026-12-13: "There is no project opening"): a double click shows its explorer, and
    // writing here begins a chat in it.
    titleRow.append( element( 'h1', 'place-title', project.name ) );
    top.append( element( 'div', 'eyebrow', [ 'Project', ...holders.map( ( holder ) => 'in ' + holder.name ) ].join( ' · ' ) ), titleRow,
        element( 'p', 'project-purpose', project.purpose ? project.purpose : 'No purpose written yet.' ) );

    const facts = element( 'div', 'project-facts' );

    facts.append( stateDot( summary.state ), element( 'span', null, stateWords[ summary.state ] ),
        element( 'span', 'project-fact-separator', '·' ), element( 'span', null, latestLine( summary, now ) ) );
    top.append( facts );

    const note = noteLines( state, {}, project, now, false );

    if ( note !== null )
        top.append( note );

    root.append( top );

    const glance = element( 'div', 'glance' );
    const still = { action: null, data: {} };
    const newest = summary.chats.length === 0 ? '' : 'Newest: ' + summary.chats[ 0 ].title;

    glance.append( figure( summary.chats.length, summary.chats.length === 1 ? 'Session' : 'Sessions', newest, still, 'still' ),
        figure( summary.made, summary.made === 1 ? 'File created' : 'Files created', '', still, 'still' ),
        figure( summary.plans, summary.plans === 1 ? 'Plan' : 'Plans', '', still, 'still' ) );

    const atGlance = section( 'At a glance', null, null );

    atGlance.append( glance );
    root.append( atGlance );

    const held = projectsWithin( state, project.id );

    if ( held.length > 0 )
    {
        const heldSection = section( 'Projects within it', 'preview-held', null );
        const heldRows = element( 'div', 'rows' );
        const summaries = projectSummaries( state, now );

        heldRows.append( ...held.map( ( inner ) => projectRow( summaries.find( ( candidate ) => candidate.project.id === inner.id ), now, state ) ) );
        heldSection.append( heldRows );
        root.append( heldSection );
    }

    // The project's list is Sessions, the work Mila did there (AssistantMasterSession.md decision 7).
    const sessions = section( 'Latest Sessions', 'preview-sessions', null );
    const sessionRows = element( 'div', 'rows' );

    if ( summary.chats.length === 0 )
        sessionRows.append( element( 'div', 'empty', 'No sessions yet.' ) );
    else
        sessionRows.append( ...summary.chats.slice( 0, previewSessions ).map( ( item ) => chatRow( item, now, null, item.id === activeChatId( state ) ) ) );

    sessions.append( sessionRows );
    root.append( sessions );
}

/** A project (4.5): its head, its figures, its summary, its folders, its chats and its history. */
export function renderProject( root, state, local, now, managedRow )
{
    const project = currentProject( state );

    if ( project === null )
        return;

    const summary = projectSummaries( state, now ).find( ( candidate ) => candidate.project.id === project.id );
    const top = element( 'div', 'place-head project-head' );
    const titleRow = element( 'div', 'project-title-row' );
    const menuButton = iconButton( 'row-menu-button quiet-icon', 'more', 'Project options', 'project-menu' );

    if ( local.editing === 'name' )
        titleRow.append( editor( 'name', project.name, 'Project name', false ) );
    else
        titleRow.append( element( 'h1', 'place-title', project.name ) );

    titleRow.append( menuButton );
    top.append( element( 'div', 'eyebrow', 'Project' ), titleRow );

    if ( local.projectMenu )
        top.append( projectMenu( project ) );

    if ( local.editing === 'purpose' )
        top.append( editor( 'purpose', project.purpose ?? '', 'What the project is for', true ) );
    else
        top.append( element( 'p', 'project-purpose', project.purpose ? project.purpose : 'No purpose written yet.' ) );

    const facts = element( 'div', 'project-facts' );
    facts.append( stateDot( summary.state ), element( 'span', null, stateWords[ summary.state ] ),
        element( 'span', 'project-fact-separator', '·' ), element( 'span', null, latestLine( summary, now ) ) );

    const act = nextActionButton( state, project );

    if ( act !== null )
        facts.append( act );

    // Back to the app the project opened on (AssistantProjectApps.md 4.1).
    if ( projectApp( state ) !== null )
        facts.append( button( 'button', 'Open app', 'app-show' ) );

    top.append( facts );

    const note = noteLines( state, local, project, now, true );

    if ( note !== null )
        top.append( note );

    root.append( top );

    if ( local.confirmingProject === project.id )
        root.append( deleteQuestion( project ) );

    const glance = element( 'div', 'glance' );
    const newest = summary.chats.length === 0 ? '' : 'Newest: ' + summary.chats[ 0 ].title;

    glance.append(
        figure( summary.chats.length, summary.chats.length === 1 ? 'Session' : 'Sessions', newest, { action: 'show-section', data: { section: 'project-chats' } }, null ),
        figure( summary.made, summary.made === 1 ? 'File created' : 'Files created', '',
            summary.made === 0 ? { action: null, data: {} } : { action: 'show-section', data: { section: 'project-made' } }, summary.made === 0 ? 'still' : null ),
        figure( summary.plans, summary.plans === 1 ? 'Plan' : 'Plans', '', { action: null, data: {} }, 'still' ) );

    const atGlance = section( 'At a glance', null, null );
    atGlance.append( glance );
    root.append( atGlance, ...summaryOf( state, local, project, now ) );

    const folder = section( 'Folder', 'project-folder', null );
    const folderRows = element( 'div', 'rows' );

    if ( project.root === null || typeof project.root !== 'object' )
        folderRows.append( element( 'div', 'empty', 'No folder yet.' ) );
    else
        folderRows.append( rootRow( project, project.root ) );

    folder.append( folderRows );
    root.append( folder, withinOf( state, project ) );

    const held = projectsWithin( state, project.id );

    if ( held.length > 0 )
    {
        const heldSection = section( 'Projects within it', 'project-held', null );
        const heldRows = element( 'div', 'rows' );

        heldRows.append( ...held.map( ( inner ) => heldRow( inner ) ) );
        heldSection.append( heldRows );
        root.append( heldSection );
    }

    // The work each chat did in the project, never a conversation of its own (AssistantMasterSession.md 4.3, decision 7).
    const chats = section( 'Sessions', 'project-chats', null );
    const chatRows = element( 'div', 'rows' );

    if ( summary.chats.length === 0 )
        chatRows.append( element( 'div', 'empty', 'No sessions yet.' ) );
    else
        chatRows.append( ...summary.chats.map( ( item ) => managedRow( item, now, null ) ) );

    chats.append( chatRows );
    root.append( chats );

    const made = madeInProject( state, project.id );

    if ( made.length > 0 )
    {
        const madeSection = section( 'Created', 'project-made', null );
        const madeRows = element( 'div', 'rows' );

        madeRows.append( ...made.map( ( entry ) => madeRow( entry, now ) ) );
        madeSection.append( madeRows );
        root.append( madeSection );
    }

    const events = state.events.filter( ( event ) => event.project === project.id || event.from === project.id );

    if ( events.length === 0 )
        return;

    const history = section( 'History', 'project-history', null );
    const timeline = element( 'div', 'timeline' );

    for ( const recorded of events )
    {
        const entry = element( 'div', 'event ' + ( recorded.who === 'mila' ? 'mila' : 'you' ) );
        const text = element( 'div', 'event-text' );
        const named = ( id ) => ( id === project.id ? project.name : state.projects.find( ( other ) => other.id === id )?.name ?? null );

        text.append( element( 'div', 'event-line', activityText( { kind: 'project', recorded, to: named( recorded.project ), from: named( recorded.from ) } ) ),
            element( 'div', 'event-where', ( recorded.who === 'mila' ? 'Mila' : 'You' ) + ' · ' + dayLabel( new Date( recorded.time ).setHours( 0, 0, 0, 0 ), now ) ) );
        entry.append( element( 'span', 'event-time', clockLabel( recorded.time ) ), text );
        timeline.append( entry );
    }

    history.append( timeline );
    root.append( history );
}
