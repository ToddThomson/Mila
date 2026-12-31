// All projects and a project (AssistantInterface.md 4.4, 4.5), drawn into the places' pane from the session's records.
// The places view owns the pane, its clicks and the rows' menus; this draws what a project's places show.

import { element, button, iconButton, planList } from '../dom.js';
import { matchingProjects, projectFilters, projectSummaries, currentProject, madeInProject, projectNextAction, projectHolder, projectsWithin, projectStateHolding, appFailed,
    placesForProject, previewedProject, isBusy, activeChatId } from '../state.js';
import { whenLabel, progressLine, folderName, activityText, dayLabel, clockLabel, appProblemLine, fixAppLabel } from '../format.js';
import { head, section, figure, stateDot, stateWords, pulseStrip, countsLine, helpMark, suggestedParts } from './place-parts.js';

const filterWords = { all: 'All', waiting: 'Needs you', active: 'Active', quiet: 'Quiet' };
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
    const card = button( 'project-card', null, 'focus-project' );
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

    if ( note.exposed === true )
        parts.push( 'after reading files or pages' );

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
 * One of Mila's notes of the project, as plain lines under its purpose: the note's summary, its open questions and
 * its next step, where it came from, and *Edit note* and *Clear note*. No heading and nothing at all without a
 * note (review, 2026-12-10: the heading's words were the fluff, not the note). Null when there is none.
 */
function noteLines( state, local, project, note, now )
{
    if ( note === null || typeof note !== 'object' )
        return null;

    const block = element( 'div', 'project-note' );

    if ( local.editing === 'understanding' && local.editingNote === note.id )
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

    const edit = button( 'link', 'Edit note', 'understanding-edit' );
    const remove = button( 'link', 'Clear note', 'understanding-clear' );

    edit.dataset.note = note.id;
    remove.dataset.note = note.id;
    remove.dataset.project = project.id;
    source.append( ' · ', edit, ' · ', remove );
    block.append( source );

    return block;
}

/** What the person acts on (4.5): their instructions, and beside them any Mila suggested. */
function summaryOf( state, local, project, now )
{
    const parts = [];
    const instructions = section( 'Instructions', 'project-instructions',
        local.editing === 'instructions' ? null : button( 'link', project.instructions ? 'Edit' : 'Write instructions', 'project-instructions' ) );

    if ( local.editing === 'instructions' )
        instructions.append( editor( 'instructions', project.instructions ?? '', 'Instructions for Mila in this project', true ) );
    else
        instructions.append( element( 'p', project.instructions ? 'project-instructions-text' : 'empty',
            project.instructions ? project.instructions : 'None yet.' ) );

    if ( project.suggested_instructions !== null && typeof project.suggested_instructions === 'object' )
    {
        const suggested = element( 'div', 'project-suggestion' );

        suggested.append( element( 'span', 'note-label', 'Mila suggests' ), ...suggestedParts( project ) );
        instructions.append( suggested );
    }

    parts.push( instructions );

    return parts;
}

/**
 * The project's plan (AssistantMasterSession.md 4.4): how far it came and each step as it stands, the step under way
 * spinning only while Mila works on it. A plan with nothing left to do is one line. None is drawn when there is none.
 */
function planOf( state, project )
{
    const plan = project.plan ?? null;

    if ( plan === null )
        return [];

    const shown = section( 'Plan', 'project-plan', null );

    shown.append( element( 'div', 'plan-progress', progressLine( plan.progress ) ) );

    if ( plan.progress.finished < plan.progress.steps )
    {
        const working = isBusy( state ) && activeChatId( state ) === plan.conversation;

        shown.append( planList( plan.steps, working ) );
    }

    return [ shown ];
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
    // and what it means behind the i, never in a line on the page (review, 2026-12-10).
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
function heldRow( state, project )
{
    const row = button( 'row project-row', null, 'focus-project' );
    const main = element( 'span', 'row-main' );

    row.dataset.project = project.id;
    main.append( element( 'span', 'row-title', project.name ),
        element( 'span', 'row-sub', project.purpose ? project.purpose : 'No purpose written' ) );
    row.append( stateDot( projectStateHolding( state, project.id ) ), main );

    return row;
}

/** A project (4.5): its head, its figures, its summary, its folders, its chats and its history. */
export function renderProject( root, state, local, now, managedRow )
{
    // A single click in the Workspace Explorer shows the same page as the project in focus (2026-12-16: the
    // subset had no reason).
    const project = state.place === 'preview' ? previewedProject( state ) : currentProject( state );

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

    // Its app, from either click (AssistantProjectApps.md 4.1; 2026-12-16: no way to the app from the project's
    // page); shown by a click, the project comes into focus on it.
    const app = state.apps?.[ project.id ];

    // An app that couldn't open says so here, as the app and the Workspace do, with the one thing to do
    // (2026-12-16: the note and the error guide the person, and say the same).
    let appProblem = null;

    if ( appFailed( state, project.id ) )
    {
        const fix = button( 'button primary', fixAppLabel( project.app ), 'app-fix' );

        fix.dataset.project = project.id;
        appProblem = element( 'div', 'app-failure project-app-failure' );
        appProblem.append( element( 'p', 'app-failure-line', appProblemLine( project.app ) ), fix );
    }
    else if ( app !== null && typeof app === 'object' )
    {
        const open = button( 'button', 'Open app', 'app-show' );

        open.dataset.project = project.id;
        facts.append( open );
    }

    top.append( facts );

    if ( appProblem !== null )
        top.append( appProblem );

    // The clean note, and the one that rests on files or pages (AssistantWhatTheModelIsTold.md 5.1).
    for ( const kept of [ project.understanding ?? null, project.understanding_marked ?? null ] )
    {
        const note = noteLines( state, local, project, kept, now );

        if ( note !== null )
            top.append( note );
    }

    root.append( top );

    if ( local.confirmingProject === project.id )
        root.append( deleteQuestion( project ) );

    const glance = element( 'div', 'glance' );
    const newest = summary.chats.length === 0 ? '' : 'Newest: ' + summary.chats[ 0 ].title;

    glance.append(
        figure( summary.chats.length, summary.chats.length === 1 ? 'Chat' : 'Chats', newest, { action: 'show-section', data: { section: 'project-chats' } }, null ),
        figure( summary.made, summary.made === 1 ? 'File created' : 'Files created', '',
            summary.made === 0 ? { action: null, data: {} } : { action: 'show-section', data: { section: 'project-made' } }, summary.made === 0 ? 'still' : null ) );

    const atGlance = section( 'At a glance', null, null );
    atGlance.append( glance );
    root.append( atGlance, ...planOf( state, project ), ...summaryOf( state, local, project, now ) );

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
        const heldSection = section( 'Projects', 'project-held', null );
        const heldRows = element( 'div', 'rows' );

        heldRows.append( ...held.map( ( inner ) => heldRow( state, inner ) ) );
        heldSection.append( heldRows );
        root.append( heldSection );
    }

    // The chats that talked in the project: one Mila, one conversation, routed to the project in focus.
    const chats = section( 'Chats', 'project-chats', null );
    const chatRows = element( 'div', 'rows' );

    if ( summary.chats.length === 0 )
        chatRows.append( element( 'div', 'empty', 'No chats yet.' ) );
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
