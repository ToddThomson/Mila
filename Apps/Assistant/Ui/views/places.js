// The places of the workspace (AssistantInterface.md 4): the overview the window opens on, all projects and a project,
// all chats, activity, and what Mila can reach. Each is drawn from the session's records; the open chat is the
// transcript's.

import { element, button, iconButton, clear, appIcons } from '../dom.js';
import { workspaceOverview, listedChats, activityDays, activityKinds, reachOverview, projectOfChat, activeChatId, rememberedFrom } from '../state.js';
import { attentionLine, activityText, longDate, dayLabel, clockLabel, toolWord, folderName, gatheredLine, appProblemLine, fixAppLabel } from '../format.js';
import { head, section, chatRow, figure, suggestedParts } from './place-parts.js';
import { renderProjects, renderProject, projectCard } from './projects.js';

/** The project the pane shows: the one selected in the Workspace Explorer, or the one in focus. */
function shownProjectId( state )
{
    return state.place === 'preview' ? state.previewId : state.projectId;
}

const activityFilters = { all: 'Everything', project: 'Projects', chat: 'Chats', file: 'Created', plan: 'Plans', sent: 'Sent from this computer' };

// What the person can do about a reply that ended early: one cut short can be finished; one that ran out of room or
// failed is opened, since asking again there would end the same way.
const replyActions = { length: 'Ask Mila to finish', context: 'Open the chat', error: 'Open the chat' };
const finishRequest = 'Please finish your last reply.';

export function createPlacesView( scroller, root, actions )
{
    const local = {
        query: '', kind: 'all', menuFor: null, renaming: null, confirming: null, forgetting: [],
        projectQuery: '', projectFilter: 'all', projectSort: 'recent', projectMenu: false, editing: null, editingNote: null, confirmingProject: null
    };
    const search = element( 'input', 'search-input' );
    const projectSearch = element( 'input', 'search-input' );
    const list = element( 'div', 'rows chat-rows' );

    let lastKey = '';
    let lastPlace = null;

    search.type = 'search';
    search.placeholder = 'Search chats';
    search.setAttribute( 'aria-label', 'Search chats' );
    search.autocomplete = 'off';
    search.addEventListener( 'input', onSearchInput );

    projectSearch.type = 'search';
    projectSearch.placeholder = 'Search projects';
    projectSearch.setAttribute( 'aria-label', 'Search projects' );
    projectSearch.autocomplete = 'off';
    projectSearch.addEventListener( 'input', () =>
    {
        local.projectQuery = projectSearch.value;
        redraw();
    } );

    function onSearchInput()
    {
        local.query = search.value;
        redraw();
    }

    function redraw()
    {
        lastKey = '';
        render( actions.getState() );
    }

    function changeLocal( change )
    {
        Object.assign( local, change );
        redraw();
    }

    function onClick( event )
    {
        const target = event.target.closest( '[data-action]' );

        if ( target === null || !root.contains( target ) )
            return;

        const action = target.dataset.action;
        const identifier = target.dataset.identifier;

        if ( action === 'open-place' )
            actions.openPlace( target.dataset.place );

        if ( action === 'open-conversation' )
            actions.openConversation( identifier );

        if ( action === 'finish-reply' )
            actions.openConversation( identifier, finishRequest );

        if ( action === 'open-creation' )
            actions.openCreation( identifier, { path: target.dataset.path } );

        if ( action === 'show-section' )
            root.querySelector( '#' + target.dataset.section )?.scrollIntoView( { block: 'start' } );

        if ( action === 'activity-kind' )
            changeLocal( { kind: target.dataset.kind } );

        if ( action === 'show-sent' )
        {
            local.kind = 'sent';
            actions.openPlace( 'activity' );
        }

        if ( action === 'remove-folder' )
            actions.send( { type: 'reach.remove', kind: 'folder', id: identifier ?? '' } );

        if ( action === 'remove-allowed' )
            actions.send( { type: 'reach.remove', kind: 'allowed', name: target.dataset.name } );

        if ( action === 'row-menu' )
            changeLocal( { menuFor: local.menuFor === identifier ? null : identifier, confirming: null } );

        if ( action === 'undo-project' )
            actions.send( { type: 'project.undo', id: target.dataset.project } );

        if ( action === 'activity-earlier' )
            actions.send( { type: 'activity.open', kind: null, before: actions.getState().eventsBefore } );

        onProjectClick( action, target );

        if ( action === 'rename' )
            changeLocal( { menuFor: null, renaming: identifier } );

        // What still waits is forgotten with its chat unless the person says otherwise; what they kept stays.
        if ( action === 'delete' )
            changeLocal( { menuFor: null, confirming: identifier,
                forgetting: rememberedFrom( actions.getState(), identifier ).filter( ( entry ) => entry.state === 'waiting' ).map( ( entry ) => entry.id ) } );

        if ( action === 'keep-remembered' )
        {
            const entry = target.dataset.entry;

            changeLocal( { forgetting: local.forgetting.includes( entry ) ? local.forgetting.filter( ( id ) => id !== entry ) : [ ...local.forgetting, entry ] } );
        }

        if ( action === 'delete-confirmed' )
        {
            actions.send( { type: 'conversation.delete', id: identifier, forget: local.forgetting } );
            changeLocal( { confirming: null } );
        }

        if ( action === 'delete-cancelled' )
            changeLocal( { confirming: null } );
    }

    /** What the projects' places do (4.4, 4.5); every change is one `project.update` or `project.delete`. */
    function onProjectClick( action, target )
    {
        const project = target.dataset.project;

        if ( action === 'focus-project' )
            actions.focusProject( project );

        if ( action === 'preview-project' )
            actions.previewProject( project );

        if ( action === 'app-fix' )
            actions.askMilaToFix( project );

        if ( action === 'app-show' )
        {
            if ( actions.getState().place !== 'project' )
                actions.focusProjectWithExplorer( project );

            actions.dispatch( { type: 'app.show' } );
        }

        if ( action === 'new-project' )
            actions.newProject();

        if ( action === 'project-filter' )
            changeLocal( { projectFilter: target.dataset.filter } );

        if ( action === 'project-sort' )
            changeLocal( { projectSort: target.dataset.sort } );

        if ( action === 'project-menu' )
            changeLocal( { projectMenu: !local.projectMenu } );

        if ( action === 'project-rename' )
            changeLocal( { projectMenu: false, editing: 'name' } );

        if ( action === 'project-purpose' )
            changeLocal( { projectMenu: false, editing: 'purpose' } );

        if ( action === 'project-change-folder' )
            actions.chooseProjectFolder( project );

        if ( action === 'project-delete' )
            changeLocal( { projectMenu: false, confirmingProject: project } );

        if ( action === 'project-delete-keep' || action === 'project-delete-all' )
        {
            actions.send( { type: 'project.delete', id: project, conversations: action === 'project-delete-all' ? 'delete' : 'keep' } );
            changeLocal( { confirmingProject: null } );
        }

        if ( action === 'project-delete-cancel' )
            changeLocal( { confirmingProject: null } );

        onUnderstandingClick( action, target );
    }

    /** What the project's summary does (4.5, 5.6): the person edits or clears a note, and uses or declines what Mila suggested. */
    function onUnderstandingClick( action, target )
    {
        const state = actions.getState();
        const projectId = target.dataset.project ?? shownProjectId( state );

        if ( action === 'project-instructions' )
            changeLocal( { editing: 'instructions' } );

        if ( action === 'understanding-edit' )
            changeLocal( { editing: 'understanding', editingNote: target.dataset.note } );

        if ( action === 'understanding-cancel' )
            changeLocal( { editing: null } );

        if ( action === 'understanding-save' )
        {
            const fields = {};

            for ( const field of root.querySelectorAll( '.note-field' ) )
                fields[ field.dataset.field ] = field.dataset.field === 'questions'
                    ? field.value.split( '\n' ).map( ( line ) => line.trim() ).filter( ( line ) => line.length > 0 ) : field.value.trim();

            actions.send( { type: 'project.update', id: projectId, note: local.editingNote, understanding: fields } );
            changeLocal( { editing: null } );
        }

        if ( action === 'understanding-clear' )
            actions.send( { type: 'project.update', id: projectId, note: target.dataset.note, understanding: null } );

        if ( action === 'instructions-use' || action === 'instructions-decline' )
            actions.send( { type: 'instructions.decide', project: projectId, id: target.dataset.suggestion, decision: action === 'instructions-use' ? 'use' : 'decline' } );
    }

    /** What Mila may do in a project's folder, which every chat in it holds (AssistantProjects.md 2.1). */
    function onChange( event )
    {
        const within = event.target.closest( '.project-within-choice' );

        // What holds the project (AssistantWorkspaceNodes.md 5): an empty value is the Workspace.
        if ( within !== null )
        {
            actions.send( { type: 'project.update', id: within.dataset.project, within: within.value === '' ? null : within.value } );

            return;
        }

        const select = event.target.closest( '.folder-access' );

        if ( select === null )
            return;

        actions.send( { type: 'project.update', id: select.dataset.project, root: { access: select.value } } );
    }

    /** A project's name or purpose, as edited in its head; an empty name is not one. */
    function commitProjectEdit( input )
    {
        const kind = input.dataset.edit;
        const state = actions.getState();
        const project = state.projects.find( ( candidate ) => candidate.id === shownProjectId( state ) );
        const value = input.value.trim();

        local.editing = null;

        if ( project !== undefined && kind === 'name' && value.length > 0 && value !== project.name )
            actions.send( { type: 'project.update', id: project.id, name: value } );

        if ( project !== undefined && kind === 'purpose' && value !== ( project.purpose ?? '' ) )
            actions.send( { type: 'project.update', id: project.id, purpose: value } );

        if ( project !== undefined && kind === 'instructions' && value !== ( project.instructions ?? '' ) )
            actions.send( { type: 'project.update', id: project.id, instructions: value } );

        redraw();
    }

    function commitRename( input )
    {
        const identifier = input.dataset.identifier;
        const title = input.value.trim();
        const conversation = actions.getState().conversations.find( ( item ) => item.id === identifier );

        if ( conversation !== undefined && title.length > 0 && title !== conversation.title )
            actions.send( { type: 'conversation.rename', id: identifier, title } );

        changeLocal( { renaming: null } );
    }

    function onKeyDown( event )
    {
        const input = event.target.closest( '.rename-input' );

        if ( input === null )
            return;

        event.stopPropagation();

        // A project's name or purpose; a purpose takes a new line with Shift.
        if ( input.dataset.edit !== undefined )
        {
            if ( event.key === 'Enter' && !event.shiftKey )
            {
                event.preventDefault();
                commitProjectEdit( input );
            }

            if ( event.key === 'Escape' )
                changeLocal( { editing: null } );

            return;
        }

        if ( event.key === 'Enter' )
            commitRename( input );

        if ( event.key === 'Escape' )
            changeLocal( { renaming: null } );
    }

    function onFocusOut( event )
    {
        const input = event.target.closest( '.rename-input' );

        if ( input !== null && input.dataset.edit !== undefined && local.editing !== null )
            commitProjectEdit( input );
        else if ( input !== null && local.renaming !== null )
            commitRename( input );
    }

    function onDocumentClick( event )
    {
        const outside = event.target.closest( '.row-menu, .row-menu-button' ) === null;

        if ( ( local.menuFor !== null || local.projectMenu ) && outside )
            changeLocal( { menuFor: null, projectMenu: false } );
    }

    root.addEventListener( 'click', onClick );

    // A project in a selector opens on a double click, as in the Workspace Explorer (AssistantWorkspaceNodes.md 5.1).
    root.addEventListener( 'dblclick', ( event ) =>
    {
        const row = event.target.closest( '[data-action="preview-project"]' );

        if ( row === null || !root.contains( row ) )
            return;

        event.preventDefault();
        actions.focusProjectWithExplorer( row.dataset.project );
    } );

    root.addEventListener( 'change', onChange );
    root.addEventListener( 'keydown', onKeyDown );
    root.addEventListener( 'focusout', onFocusOut );
    document.addEventListener( 'click', onDocumentClick );

    // ---- The workspace overview (4.3) -----------------------------------------------------------

    function noticeFor( row )
    {
        if ( row.kind === 'changed' )
            return changedNotice( row );

        const notice = element( 'div', 'notice-card waiting' );
        const actionsRow = element( 'div', 'notice-actions' );
        const item = row.item;
        const finishing = row.kind === 'reply' && item.finish === 'length';
        const label = row.kind === 'setup' ? 'Continue' : row.kind === 'plan' || row.kind === 'failed' ? 'Open the chat' : replyActions[ item.finish ];
        const act = button( 'button', label, finishing ? 'finish-reply' : 'open-conversation' );
        const project = projectOfChat( actions.getState(), item );

        act.dataset.identifier = item.id;
        actionsRow.append( act );
        notice.append( element( 'div', 'notice-kind', project === null ? 'Needs you' : 'Needs you · ' + project.name ),
            element( 'div', 'notice-title', item.title ), element( 'div', 'notice-text', attentionLine( row ) ), actionsRow );

        return notice;
    }

    /** An app that couldn't open (MilaVision 9.3, a stuck signal the window sees): the one thing to do is ask Mila. */
    function appNotice( project )
    {
        const notice = element( 'div', 'notice-card waiting' );
        const actionsRow = element( 'div', 'notice-actions' );
        const fix = button( 'button primary', fixAppLabel( project.app ), 'app-fix' );

        fix.dataset.project = project.id;
        actionsRow.append( fix );
        notice.append( element( 'div', 'notice-kind', 'Needs you · ' + project.name ),
            element( 'div', 'notice-title', appProblemLine( project.app ) ), actionsRow );

        return notice;
    }

    /** Instructions Mila suggested for a project, which are given to no chat until the person uses them. */
    function instructionsNotice( project )
    {
        const notice = element( 'div', 'notice-card waiting' );

        notice.append( element( 'div', 'notice-kind', 'Needs you · ' + project.name ),
            element( 'div', 'notice-title', 'Mila suggests instructions' ), ...suggestedParts( project ) );

        return notice;
    }

    /** What Mila noticed (4.3): a file it wrote changed on disk since; it opens where the file came from. */
    function changedNotice( row )
    {
        const notice = element( 'div', 'notice-card' );
        const actionsRow = element( 'div', 'notice-actions' );
        const act = button( 'button', 'Where it came from', 'open-creation' );
        const project = projectOfChat( actions.getState(), row.item );

        act.dataset.identifier = row.item.id;
        act.dataset.path = row.file.path;
        actionsRow.append( act );
        notice.append( element( 'div', 'notice-kind', project === null ? 'Mila noticed' : 'Mila noticed · ' + project.name ),
            element( 'div', 'notice-title', folderName( row.file.path ) ), element( 'div', 'notice-text', attentionLine( row ) ), actionsRow );

        return notice;
    }

    /** A project Mila made on the person's yes (4.3, 5.4), while nothing has changed it and it can be undone. */
    function suggestionNotice( row )
    {
        const notice = element( 'div', 'notice-card suggestion-card' );
        const actionsRow = element( 'div', 'notice-actions' );
        // Its name brings it into focus; nothing opens a project.
        const title = button( 'link notice-title', row.project.name, 'focus-project' );
        const undo = button( 'button quiet', 'Undo', 'undo-project' );
        const root = row.project.root ?? null;

        title.dataset.project = row.project.id;
        undo.dataset.project = row.project.id;

        // The folder Mila made is changed while it is empty, as the project's page offers (AssistantProjects.md 2.1).
        if ( root !== null && root.made === true )
        {
            const change = button( 'button quiet', 'Change folder…', 'project-change-folder' );

            change.dataset.project = row.project.id;
            actionsRow.append( change );
        }

        actionsRow.append( undo );
        notice.append( element( 'div', 'notice-kind', 'Made from Mila\'s suggestion' ), title );

        const gathered = gatheredLine( row.offer );

        if ( gathered !== null )
            notice.append( element( 'div', 'notice-text', gathered.replace( /^Gathers/, 'Gathered' ) ) );

        if ( root !== null )
        {
            const where = element( 'div', 'notice-text', 'In ' + root.path );

            where.title = root.path;
            notice.append( where );
        }

        notice.append( actionsRow );

        return notice;
    }

    /** The figure's words, naming what it counts. */
    function needsYouLabel( projects, chats )
    {
        if ( projects > 0 && chats > 0 )
            return 'Projects and chats need you';

        if ( chats > 0 )
            return chats === 1 ? 'Chat needs you' : 'Chats need you';

        return projects === 1 ? 'Project needs you' : 'Projects need you';
    }

    /** What a project waiting on the person has in *Needs you*, in a few words: "a note and an app". */
    function whatProjectNeeds( state, overview, project )
    {
        const counts = new Map();
        const add = ( kind ) => counts.set( kind, ( counts.get( kind ) ?? 0 ) + 1 );

        for ( const row of overview.waiting )
        {
            if ( projectOfChat( state, row.item )?.id === project.id )
                add( row.kind );
        }

        if ( overview.brokenApps.some( ( broken ) => broken.id === project.id ) )
            add( 'app' );

        if ( overview.instructed.some( ( suggested ) => suggested.id === project.id ) )
            add( 'instructions' );

        const words = { setup: [ 'the setup', 'the setup' ], plan: [ 'a plan', 'plans' ], failed: [ 'a failed step', 'failed steps' ],
            reply: [ 'a reply', 'replies' ], app: [ 'an app', 'apps' ],
            instructions: [ 'its instructions', 'its instructions' ] };
        const parts = Array.from( counts, ( [ kind, count ] ) => count === 1 ? words[ kind ][ 0 ] : count + ' ' + words[ kind ][ 1 ] );

        return parts.length <= 1 ? parts.join( '' ) : parts.slice( 0, -1 ).join( ', ' ) + ' and ' + parts.at( -1 );
    }

    /**
     * The overview's figures (4.3): with projects, *Projects*, what needs the person (the projects, by name, with what
     * each needs) and *Chats* (those in no project); with none, *Chats* and what needs the person.
     */
    function glanceOf( overview )
    {
        const glance = element( 'div', 'glance' );
        const waiting = overview.waiting;
        const anything = waiting.length + overview.brokenApps.length + overview.instructed.length > 0;
        const toWaiting = anything ? { action: 'show-section', data: { section: 'needs-you' } } : { action: null, data: {} };

        if ( overview.projects.length === 0 )
        {
            const newest = overview.newest === null ? 'None yet' : 'Newest: ' + overview.newest.title;
            const waitingNote = waiting.length === 0 ? 'Nothing right now' : waiting.map( ( row ) => row.item.title ).join( ', ' );

            glance.append( figure( overview.chatCount, overview.chatCount === 1 ? 'Chat' : 'Chats', newest, { action: 'open-place', data: { place: 'chats' } }, null ),
                figure( waiting.length, needsYouLabel( 0, waiting.length ), waitingNote, toWaiting, waiting.length > 0 ? 'attention' : null ) );

            return glance;
        }

        // Projects and chats waiting, each once however many cards it has in *Needs you* (2026-12-16: the
        // figure counts projects waiting), the unit and what each needs said so a skim takes it in
        // (the same day: nothing for the person to work out).
        const state = actions.getState();
        const projectsWaiting = overview.waitingProjects.map( ( summary ) => summary.project );
        const looseWaiting = waiting.filter( ( row ) => projectOfChat( state, row.item ) === null ).length;
        const waitingCount = projectsWaiting.length + looseWaiting;
        const waitingNote = waitingCount === 0 ? 'Nothing right now'
            : [ ...projectsWaiting.map( ( project ) => project.name + ': ' + whatProjectNeeds( state, overview, project ) ),
                ...( looseWaiting > 0 ? [ looseWaiting + ( looseWaiting === 1 ? ' chat' : ' chats' ) ] : [] ) ].join( ' · ' );
        const active = overview.activeCount;

        glance.append(
            figure( overview.projects.length, overview.projects.length === 1 ? 'Project' : 'Projects', active === 0 ? 'None with work under way' : active + ' with work under way',
                { action: 'open-place', data: { place: 'projects' } }, null ),
            figure( waitingCount, needsYouLabel( projectsWaiting.length, looseWaiting ), waitingNote, toWaiting, waitingCount > 0 ? 'attention' : null ),
            figure( overview.chatCount, overview.chatCount === 1 ? 'Chat' : 'Chats', overview.newest === null ? 'None yet' : 'Newest: ' + overview.newest.title,
                { action: 'open-place', data: { place: 'chats' } }, null ) );

        return glance;
    }

    function renderWorkspace( state, now )
    {
        const overview = workspaceOverview( state );
        const waiting = overview.waiting;
        const needed = waiting.length + overview.brokenApps.length + overview.instructed.length;

        const atGlance = section( 'At a glance', null, null );
        atGlance.append( glanceOf( overview ) );
        root.append( head( longDate( now ), 'Workspace' ) );

        // Every project's app, at any depth, as a home screen's: a click brings its project into focus on it
        // (2026-12-16: a launcher, not an app of the Workspace's own).
        const withApps = state.projects.filter( ( project ) => typeof project.app === 'string' && project.app.length > 0 )
            .sort( ( left, right ) => left.app.localeCompare( right.app ) );

        if ( withApps.length > 0 )
        {
            const apps = section( 'Apps', 'workspace-apps', null );
            const tiles = element( 'div', 'app-tiles' );

            for ( const project of withApps )
            {
                const tile = button( 'app-tile', null, 'app-show' );
                const icon = element( 'span', 'app-tile-icon' );

                icon.innerHTML = appIcons[ project.app_icon ] ?? appIcons.app;
                tile.dataset.project = project.id;
                tile.title = project.name;
                tile.append( icon, element( 'span', 'app-tile-name', project.app ) );
                tiles.append( tile );
            }

            apps.append( tiles );
            root.append( apps );
        }

        root.append( atGlance );

        if ( needed > 0 || overview.suggested.length > 0 || overview.noticed.length > 0 )
        {
            const title = needed > 0 ? 'Needs you' : overview.suggested.length > 0 ? 'Mila made' : 'Mila noticed';
            const needs = section( title, 'needs-you', null );
            const notices = element( 'div', 'notices' );

            notices.append( ...waiting.map( noticeFor ), ...overview.brokenApps.map( appNotice ),
                ...overview.instructed.map( instructionsNotice ),
                ...overview.suggested.map( suggestionNotice ),
                ...overview.noticed.map( noticeFor ) );
            needs.append( notices );
            root.append( needs );
        }

        if ( overview.recentProjects.length > 0 )
        {
            // The count is the figure's above; with one, "All 1 project" read wrong (walk, 2026-12-01).
            const allProjects = button( 'link', 'All projects', 'open-place' );
            const cards = element( 'div', 'project-cards' );

            allProjects.dataset.place = 'projects';
            cards.append( ...overview.recentProjects.map( ( summary ) => projectCard( summary, now ) ) );

            const recent = section( 'Recent projects', 'recent-projects', allProjects );
            recent.append( cards );
            root.append( recent );
        }

        // All of the section's chats, as *All projects* is all of the projects; the list it opens is called *Chats* (4.6).
        const all = button( 'link', 'All chats', 'open-place' );
        all.dataset.place = 'chats';

        // A chat is a session in no project; a project's sessions are listed with it.
        // Named as Recent projects is, since it holds only the newest (review, 2026-12-10).
        const chats = section( 'Recent chats', 'chats', overview.chatCount > 0 ? all : null );
        const rows = element( 'div', 'rows' );

        if ( overview.chats.length === 0 )
            rows.append( element( 'div', 'empty', 'No chats yet.' ) );
        else
            rows.append( ...overview.chats.map( ( item ) => chatRow( item, now, null, item.id === activeChatId( state ) ) ) );

        chats.append( rows );
        root.append( chats );
    }

    // ---- Chats (4.6) ------------------------------------------------------------------------------

    /** What Mila remembers of the person from a chat, each to keep or not when the chat goes (AssistantPersonRecord.md 3.1). */
    function rememberedChoices( identifier )
    {
        const entries = rememberedFrom( actions.getState(), identifier );

        if ( entries.length === 0 )
            return [];

        const choices = element( 'div', 'remembered-choices' );

        choices.append( element( 'div', 'remembered-label', 'Mila learned this about you from it. Keep:' ) );

        for ( const entry of entries )
        {
            const choice = element( 'label', 'remembered-choice' );
            const box = element( 'input' );

            box.type = 'checkbox';
            box.checked = !local.forgetting.includes( entry.id );
            box.dataset.action = 'keep-remembered';
            box.dataset.entry = entry.id;
            choice.append( box, element( 'span', '', entry.text ) );
            choices.append( choice );
        }

        return [ choices ];
    }

    function managedRow( item, now, where )
    {
        const holder = element( 'div', 'row-holder' );

        if ( local.renaming === item.id )
        {
            const input = element( 'input', 'rename-input' );
            input.value = item.title;
            input.dataset.identifier = item.id;
            input.setAttribute( 'aria-label', 'Chat title' );
            holder.append( input );

            return holder;
        }

        if ( local.confirming === item.id )
        {
            const confirm = button( 'button danger', 'Delete', 'delete-confirmed' );
            confirm.dataset.identifier = item.id;
            holder.classList.add( 'confirming' );
            holder.append( element( 'span', 'confirm-question', 'Delete “' + item.title + '”?' ), ...rememberedChoices( item.id ), confirm,
                button( 'button quiet', 'Cancel', 'delete-cancelled' ) );

            return holder;
        }

        const menuButton = iconButton( 'row-menu-button quiet-icon', 'more', 'Chat options', 'row-menu' );
        menuButton.dataset.identifier = item.id;
        holder.append( chatRow( item, now, where, item.id === activeChatId( actions.getState() ) ), menuButton );

        if ( local.menuFor === item.id )
        {
            const menu = element( 'div', 'row-menu menu' );
            const rename = button( 'menu-item', 'Rename', 'rename' );
            const remove = button( 'menu-item danger', 'Delete', 'delete' );

            holder.classList.add( 'menu-open' );
            rename.dataset.identifier = item.id;
            remove.dataset.identifier = item.id;
            menu.append( rename, remove );
            holder.append( menu );
        }

        return holder;
    }

    function renderChats( state, now )
    {
        // Every chat is in no project, so none is told apart by where it is (2026-12-01: the list needs no
        // filter buttons).
        const shown = listedChats( state, local.query );
        const tools = element( 'div', 'tools' );

        if ( search.value !== local.query )
            search.value = local.query;

        tools.append( search );
        clear( list );

        if ( shown.length === 0 )
            list.append( element( 'div', 'empty', local.query.trim().length === 0 ? 'No chats yet.' : 'No chat matches.' ) );
        else
            list.append( ...shown.map( ( item ) => managedRow( item, now, null ) ) );

        root.append( head( 'Workspace', 'Chats' ), tools, list );

        const input = list.querySelector( '.rename-input' );

        if ( input !== null )
        {
            input.focus();
            input.select();
        }
    }

    // ---- Activity (4.8) ---------------------------------------------------------------------------

    function renderActivity( state, now )
    {
        const tools = element( 'div', 'tools' );

        for ( const kind of activityKinds )
        {
            const filter = button( 'filter', activityFilters[ kind ], 'activity-kind' );
            filter.dataset.kind = kind;
            filter.setAttribute( 'aria-pressed', local.kind === kind ? 'true' : 'false' );
            tools.append( filter );
        }

        root.append( head( 'Workspace', 'Activity' ), tools );

        const days = activityDays( state, local.kind );

        if ( days.length === 0 )
        {
            root.append( element( 'div', 'empty activity-empty', 'Nothing yet.' ) );

            return;
        }

        for ( const day of days )
        {
            const block = element( 'section', 'day' );
            const timeline = element( 'div', 'timeline' );

            for ( const event of day.events )
            {
                const entry = element( 'div', 'event ' + event.who );
                const text = element( 'div', 'event-text' );
                const where = eventWhere( event );

                text.append( eventOpener( state, event ), element( 'div', 'event-where', where ) );
                entry.append( element( 'span', 'event-time', clockLabel( event.time ) ), text );
                timeline.append( entry );
            }

            block.append( element( 'h2', 'section-title', dayLabel( day.day, now ) ), timeline );
            root.append( block );
        }

        // The session sends its latest events; older ones come a page at a time.
        if ( state.eventsBefore !== null )
            root.append( button( 'link activity-earlier', 'Show earlier project events', 'activity-earlier' ) );
    }

    /**
     * An entry opens what it names: its chat, or for one of the session's events the chat it moved or the project it
     * names while they are stored. An event about something deleted opens nothing.
     */
    function eventOpener( state, event )
    {
        // One file opens where it came from; files written before calls had a time open their chat.
        if ( event.kind === 'file' && event.file !== undefined )
        {
            const open = button( 'link', activityText( event ), 'open-creation' );
            open.dataset.identifier = event.item.id;
            open.dataset.path = event.file.path;

            return open;
        }

        if ( event.kind !== 'project' )
        {
            const open = button( 'link', activityText( event ), 'open-conversation' );
            open.dataset.identifier = event.item.id;

            return open;
        }

        if ( event.item !== null )
        {
            const open = button( 'link', activityText( event ), 'open-conversation' );
            open.dataset.identifier = event.item.id;

            return open;
        }

        if ( event.to !== null )
        {
            const open = button( 'link', activityText( event ), 'focus-project' );
            open.dataset.project = event.project;

            return open;
        }

        return element( 'div', 'event-line', activityText( event ) );
    }

    function eventWhere( event )
    {
        if ( event.kind === 'project' )
            return event.who === 'mila' ? 'Mila' : 'You';

        if ( event.kind === 'sent' )
            return ( event.who === 'mila' ? 'Mila' : 'You' ) + ' · in ' + event.item.title + ' · to ' + event.sent.where;

        if ( event.kind === 'file' && event.reply !== undefined )
            return 'You · in ' + event.item.title;

        return event.who === 'mila' ? 'Mila · in ' + event.item.title : 'You';
    }

    // ---- What Mila can reach (4.12) ------------------------------------------------------------------

    function reachRow( title, note, remove )
    {
        const row = element( 'div', 'reach-row' );
        const main = element( 'div', 'reach-main' );

        main.append( element( 'div', 'reach-title', title ), element( 'div', 'row-sub reach-note', note ) );
        row.append( main );

        if ( remove !== null )
            row.append( remove );

        return row;
    }

    function renderReach( state )
    {
        const reach = reachOverview( state );
        const folders = section( 'Folders', null, null );
        const folderRows = element( 'div', 'rows' );

        if ( reach.folders.length === 0 && reach.projectFolders.length === 0 )
            folderRows.append( element( 'div', 'empty', 'No chat or project has a folder.' ) );

        // A project's folder is what the project is, so it is changed on the project's page, never removed here.
        for ( const folder of reach.projectFolders )
        {
            // The project's name brings it into focus, where its folder is changed.
            const focus = button( 'button quiet', folder.project.name, 'focus-project' );
            const access = folder.changes ? 'Read and write' : 'Read';

            focus.dataset.project = folder.project.id;
            folderRows.append( reachRow( folder.path, access, focus ) );
        }

        for ( const folder of reach.folders )
        {
            const remove = button( 'button quiet', 'Remove', 'remove-folder' );
            const access = folder.changes ? 'Read and write' : 'Read';

            if ( folder.id !== null )
                remove.dataset.identifier = folder.id;

            remove.setAttribute( 'aria-label', 'Remove ' + folder.path );
            folderRows.append( reachRow( folder.path, access + ' · ' + folder.title, remove ) );
        }

        folders.append( folderRows );

        const chat = section( 'Allowed for this chat', null, null );
        const allowedRows = element( 'div', 'rows' );

        if ( reach.allowed.length === 0 )
            allowedRows.append( element( 'div', 'empty', 'Nothing. Mila asks each time.' ) );

        for ( const name of reach.allowed )
        {
            const remove = button( 'button quiet', 'Remove', 'remove-allowed' );

            remove.dataset.name = name;
            allowedRows.append( reachRow( toolWord( name ), 'Without asking, until this chat ends', remove ) );
        }

        chat.append( allowedRows );

        const internet = section( 'The internet', null, button( 'link', 'See what was sent', 'show-sent' ) );
        const internetRows = element( 'div', 'rows' );

        internetRows.append( reachRow( 'Web pages', 'Mila asks before each page, showing its address', null ),
            reachRow( 'Web search', reach.webSearch ? 'Mila asks before each search, showing its words' : 'Off: no search key is set', null ),
            reachRow( 'Commands', reach.commands ? 'Mila asks before each one' : 'Off', null ) );
        internet.append( internetRows );

        root.append( head( 'Workspace', 'What Mila can reach' ), folders, chat, internet );
    }

    function render( state )
    {
        const place = state.place;

        if ( place === 'chat' )
        {
            lastPlace = place;

            return;
        }

        const now = new Date();
        const session = state.session;
        const reachKey = session === null ? null : [ session.folder, session.folder_access, session.allowed_for_chat, session.web_search, session.run_commands ];
        const key = JSON.stringify( [ place, state.projectId, state.previewId, state.projects, state.events, state.eventsBefore, state.conversations,
            state.conversationId, activeChatId( state ), session === null ? null : [ session.busy, session.project ], reachKey, local,
            Object.entries( state.apps ?? {} ).map( ( [ id, app ] ) => id + ( app === null ? ':none' : ':app' ) ), state.appFailures,
            now.getMinutes() ] );

        if ( key === lastKey )
            return;

        lastKey = key;

        // Typing in a search keeps its place; anything else redrawn keeps where the person scrolled to.
        const typing = document.activeElement === search ? search : document.activeElement === projectSearch ? projectSearch : null;
        const scrolled = place === lastPlace ? scroller.scrollTop : 0;

        clear( root );

        if ( place === 'chats' )
            renderChats( state, now );
        else if ( place === 'projects' )
            renderProjects( root, state, local, now, projectSearch );
        else if ( place === 'project' || place === 'preview' )
            renderProject( root, state, local, now, managedRow );
        else if ( place === 'activity' )
            renderActivity( state, now );
        else if ( place === 'reach' )
            renderReach( state );
        else
            renderWorkspace( state, now );

        scroller.scrollTop = scrolled;
        lastPlace = place;

        if ( typing !== null )
            typing.focus();

        const editing = root.querySelector( '.project-edit' );

        if ( editing !== null && document.activeElement !== editing )
        {
            editing.focus();
            editing.select();
        }
    }

    /** A place shown again is read from the top. */
    function reset()
    {
        local.menuFor = null;
        local.renaming = null;
        local.confirming = null;
        local.projectMenu = false;
        local.editing = null;
        local.confirmingProject = null;
        lastPlace = null;
        lastKey = '';
    }

    return { render, reset };
}
