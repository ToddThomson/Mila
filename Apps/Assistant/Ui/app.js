// The page's entry: one state reduced from every message in both directions, rendered once per
// animation frame however many messages arrived in it.

import { createTransport } from './transport.js';
import { createInitialState, reduce, isBusy, isStarting, isWelcoming, isAskingForModel, barMode, barProject, streamIdentifier, chatContext,
    explorerRoot, projectSummaries, stepStartBlock, conversationShowsExchange, shownApp, projectAppToAsk,
    otherChat } from './state.js';
import { createWorkspaceExplorerView, workspaceExplorerShown as isWorkspaceExplorerShown } from './views/workspace-explorer.js';
import { keepPlace, takeKeptPlace, placeToRestore } from './reload-place.js';
import { createNavigatorView, readLastProject } from './views/navigator.js';
import { createHeaderView } from './views/header.js';
import { createPlacesView } from './views/places.js';
import { createChatHeadView } from './views/chat-head.js';
import { createTranscriptView } from './views/transcript.js';
import { createSetupView } from './views/setup.js';
import { createDockView } from './views/dock.js';
import { createComposerView } from './views/composer.js';
import { createSettingsView } from './views/settings.js';
import { createSearchView } from './views/search.js';
import { createLicenseView } from './views/license.js';
import { createAboutView } from './views/about.js';
import { createLinkView } from './views/link.js';
import { createProgramGrantView } from './views/program-grant.js';
import { createNewProjectView } from './views/new-project.js';
import { createDevelopmentView } from './views/development.js';
import { createLogView } from './views/log.js';
import { createFileView, createPropertiesView } from './views/made.js';
import { createProjectAppView } from './views/project-app.js';
import { createExplorerView } from './views/explorer.js';
import { createSitesView } from './views/sites.js';
import { readDockLayout, keepDockLayout, moveView as layoutWithView, clampSplit, siteViews, withoutView }
    from './views/dock-layout.js';
import { menuDefinition } from './menu.js';
import { createMenuBarView } from './views/menu-bar.js';
import { readCodeStyle, keepCodeStyle, applyCodeStyle } from './code-style.js';
import { createReaderFrames } from './reader-frames.js';
import { createAppCalls } from './app-calls.js';
import { createAppChecks } from './app-checks.js';
import { hostContext, themeValues } from './app-host.js';
import { kitVersion, loadKit } from './app-kit/compose.js';
import { readersOffered } from './readers/index.js';
import { appProblemLine } from './format.js';

const narrowQuery = window.matchMedia( '(max-width: 899.98px)' );

// A Mac's shortcuts are on Command; everywhere else they are on Ctrl.
const onMac = /Mac/.test( navigator.platform );
const commandKey = onMac ? 'metaKey' : 'ctrlKey';
const otherKey = onMac ? 'ctrlKey' : 'metaKey';

const transport = await createTransport( window.location );

let state = createInitialState();
let renderPending = false;
let setupShown = null;
let shownPlace = null;

// The recent projects and chats last sent to the window, as JSON, so it is told only of a change.
let sentRecent = null;

// A step of a session's plan to show the session at, once the session is drawn: `{id, step, loaded}`.
let revealStep = null;

// What the window's picker is choosing a folder for, until it answers: the request_folder call waiting on it, or a
// project being given one.
let folderFor = null;

// The dock sites' layout, the person's (AssistantProjects.md 5); `overlay` is the site a narrow window slides over the
// pane, or null.
const surface = {
    narrow: narrowQuery.matches,
    overlay: null,
    layout: readDockLayout( windowStorage() ),
    settingsOpen: false,
    settingsArea: 'models',
    logOpen: false,
    expanded: new Set(),
    // The window's title bar is the page's to draw, with the menu in it, once the window says so (AssistantMenu.md 1).
    titleBar: false
};

function scheduleRender()
{
    if ( renderPending )
        return;

    renderPending = true;
    window.requestAnimationFrame( render );
}

function dispatch( message )
{
    state = reduce( state, message );
    scheduleRender();
}

function send( message )
{
    dispatch( message );
    transport.send( message );
}

function changeSurface( change )
{
    Object.assign( surface, change );
    scheduleRender();
}

/** A narrow window's site over the pane, from the bar's button at that end; the other closes (5). */
function toggleOverlay( site )
{
    changeSurface( { overlay: surface.overlay === site ? null : site } );
}

/** The window's own storage, or none where the page is refused it. */
function windowStorage()
{
    try
    {
        return window.localStorage;
    } catch {
        return null;
    }
}

function keepLayout()
{
    const storage = windowStorage();

    if ( storage !== null )
        keepDockLayout( storage, surface.layout );
}

function changeLayout( layout, keep )
{
    changeSurface( { layout } );

    if ( keep )
        keepLayout();
}


/**
 * A view's site folds to its rail and opens again; a narrow window's site slides over the pane instead (4.10,
 * AssistantProjects.md 5). Ctrl+B is the sidebar's, Ctrl+Shift+E the explorer's.
 */
function foldView( view )
{
    // Outside a project the panel is the Workspace Explorer's; a project with no folder has nothing to show or fold
    // (walk 17, 2026-11-29).
    if ( view === 'explorer' && explorerRoot( state ) === null && !workspaceExplorerShown() )
        return;

    const site = surface.layout.views[ view ];

    if ( surface.narrow )
    {
        toggleOverlay( site );

        return;
    }

    const sites = { ...surface.layout.sites, [ site ]: { ...surface.layout.sites[ site ], folded: !surface.layout.sites[ site ].folded } };

    changeLayout( { ...surface.layout, sites }, true );
}

/** A site's width follows a drag as it moves, and is kept when it ends. */
function resizeSite( site, width, keep )
{
    changeLayout( { ...surface.layout, sites: { ...surface.layout.sites, [ site ]: { ...surface.layout.sites[ site ], width } } }, keep );
}

/** The boundary between two views stacked in a site. */
function splitSite( site, share, keep )
{
    changeLayout( { ...surface.layout, split: { ...surface.layout.split, [ site ]: clampSplit( share ) } }, keep );
}

/** A view moved to the other site from its head's menu. */
function moveView( view, site )
{
    changeLayout( layoutWithView( surface.layout, view, site ), true );
}

function toggleExpanded( identifier )
{
    if ( surface.expanded.has( identifier ) )
        surface.expanded.delete( identifier );
    else
        surface.expanded.add( identifier );

    scheduleRender();
}

function closeOverlay()
{
    changeSurface( { overlay: null } );
}

/** Going somewhere from the sidebar, the path or a figure; a narrow window's sidebar closes once the person has. */
function openPlace( place )
{
    dispatch( { type: 'place.open', place } );
    changeSurface( { overlay: null, settingsOpen: false } );
}

/** The file open over the place closes, and the place shows again. */
function closeFile()
{
    dispatch( { type: 'creation.close' } );
}

/** The chat Mila is in, the person's one conversation, or null before they write (AssistantMasterSession.md 4.1). */
function currentChatId()
{
    return state.viewing === null ? state.conversationId : state.viewing.activeId;
}

/**
 * A chat opened from anywhere. The current one rises over the place the person is in, or, from an earlier one being read,
 * has the pane, as the session holds it, and `then` is a turn sent in it; an earlier one opens to be read, and nothing is
 * sent there (AssistantMasterSession.md 7).
 */
function openConversation( identifier, then )
{
    revealStep = null;

    if ( identifier !== null && identifier === currentChatId() )
    {
        // Opened in its context: a project's chat over the project, which comes into focus; a Workspace chat risen over
        // the Workspace, or with the pane to itself. One not loaded yet, as after a reload of the
        // page, is asked for, never shown empty.
        const home = chatContext( state, state.conversations.find( ( item ) => item.id === identifier ) );

        if ( state.viewing !== null )
            dispatch( { type: 'conversation.return' } );
        else if ( state.transcript.length === 0 )
            send( { type: 'conversation.view', id: identifier } );
        else if ( home !== null )
        {
            if ( barProject( state ) !== home )
                dispatch( { type: 'place.open', place: 'project', project: home } );

            dispatch( { type: 'conversation.raise' } );
        }
        else
            dispatch( state.place === 'chat' || barProject( state ) !== null ? { type: 'place.open', place: 'chat' } : { type: 'conversation.raise' } );

        changeSurface( { overlay: null, settingsOpen: false } );

        if ( then !== undefined && !isBusy( state ) )
            sendTurn( then, [] );

        return;
    }

    // One already asked for is not asked for again: each answer redraws the conversation, and a later one would undo what
    // the first was opened to.
    if ( identifier !== state.opening || state.place !== 'chat' )
        send( { type: 'conversation.view', id: identifier } );

    changeSurface( { overlay: null, settingsOpen: false } );
}

/** A session from a step of its plan in the Project Explorer: opened where the step began, once it has loaded. */
function openConversationAt( identifier, step )
{
    const loaded = identifier === state.conversationId && state.transcript.length > 0;

    openConversation( identifier );
    revealStep = { id: identifier, step, loaded };
}

/** A project comes into focus, its page on its summary (4.5); nothing opens a project. */
function focusProject( identifier )
{
    dispatch( { type: 'place.open', place: 'project', project: identifier } );
    changeSurface( { overlay: null, settingsOpen: false } );
}

/** The panel beside the Navigator's strip, unfolded. */
function unfoldPanel()
{
    const site = surface.layout.views.explorer;

    if ( !surface.narrow && site !== null && surface.layout.sites[ site ].folded )
        changeLayout( { ...surface.layout, sites: { ...surface.layout.sites, [ site ]: { ...surface.layout.sites[ site ], folded: false } } }, true );
}

/** A project from the Navigator or a recent list comes into focus, with its explorer beside the strip, unfolded. */
function focusProjectWithExplorer( identifier )
{
    focusProject( identifier );
    unfoldPanel();
}

function workspaceExplorerShown()
{
    return isWorkspaceExplorerShown( state );
}

/**
 * A project an explorer or a selector chose: shown in the pane, the explorer staying where it was -- the Workspace, or
 * the project @p from that holds it.
 */
function previewProject( identifier, from = null )
{
    dispatch( { type: 'place.open', place: 'preview', project: identifier, from } );
    changeSurface( { overlay: null, settingsOpen: false } );
}

/**
 * The Navigator's Workspace: the overview with the Workspace Explorer beside the strip; activated again on the overview
 * it folds the panel away, as a project's icon does.
 */
function openWorkspacePanel()
{
    const site = surface.layout.views.explorer;
    const showing = site !== null && !surface.layout.sites[ site ].folded;

    if ( state.place === 'workspace' && showing && !surface.narrow )
    {
        foldView( 'explorer' );

        return;
    }

    openPlace( 'workspace' );
    unfoldPanel();
}

const startKey = 'mila.navigator.start';

/** What the window opens on: the Workspace, or the project the person was last in (walk 22, 2026-11-30). */
function startView()
{
    try
    {
        return windowStorage()?.getItem( startKey ) === 'project' ? 'project' : 'workspace';
    } catch {
        return 'workspace';
    }
}

function setStartView( value )
{
    try
    {
        windowStorage()?.setItem( startKey, value === 'project' ? 'project' : 'workspace' );
    } catch {
        // Not kept: the window opens on the Workspace.
    }
}

function codeStyle()
{
    return readCodeStyle( windowStorage() );
}

function setCodeStyle( value )
{
    keepCodeStyle( windowStorage(), value );
    applyCodeStyle( document, codeStyle() );
}

applyCodeStyle( document, codeStyle() );

let started = false;
let projectsListed = false;
let conversationsListed = false;

function sessionStore()
{
    try
    {
        return window.sessionStorage;
    } catch {
        return null;
    }
}

// Before a reload, where the person is, for the page that follows to go back to.
window.addEventListener( 'pagehide', () => keepPlace( sessionStore(), state ) );

const keptPlace = takeKeptPlace( sessionStore() );

/**
 * Once the projects and chats are known after the setup: back to the place a reload left, or else, for a window set to
 * open on the last project, that project.
 */
function applyStartView()
{
    if ( started || !projectsListed || !conversationsListed || isStarting( state ) || isWelcoming( state ) )
        return;

    started = true;

    const back = placeToRestore( keptPlace, state );

    if ( back !== null )
    {
        if ( back.place === 'project' )
            focusProjectWithExplorer( back.id );
        else if ( back.place === 'preview' )
            previewProject( back.id );
        else if ( back.place === 'chat' )
            openConversation( back.id );
        else
            openPlace( back.place );

        return;
    }

    if ( startView() !== 'project' || state.place !== 'workspace' )
        return;

    const last = readLastProject( windowStorage() );

    if ( last !== null && state.projects.some( ( project ) => project.id === last ) )
        focusProjectWithExplorer( last );
}

/**
 * The recent projects and chats, newest first, that File's Open Recent and the taskbar's or the Dock's menu list
 * (walk 22: the recents go in File > Open Recent; 2026-12-01: a right click on Mila Assistant's icon chooses a chat or a
 * project). A chat is a session in no project; a project's sessions are reached through it.
 */
function recentItems()
{
    const projects = projectSummaries( state ).slice( 0, 5 ).map( ( summary ) => ( { id: summary.project.id, name: summary.project.name } ) );
    const chats = state.conversations.filter( ( item ) => !item.project )
        .sort( ( left, right ) => ( left.updated < right.updated ? 1 : left.updated > right.updated ? -1 : 0 ) )
        .slice( 0, 5 ).map( ( item ) => ( { id: item.id, name: item.title ?? 'New chat' } ) );

    return { projects, chats };
}

/**
 * A launch from the taskbar's or the Dock's menu, which names a chat or a project; the window sends it once the session
 * has listed both. One that names what is no longer stored opens nothing, and neither does one while the setup shows.
 */
function openLaunched( message )
{
    if ( isStarting( state ) || isWelcoming( state ) )
        return;

    if ( message.kind === 'project' && state.projects.some( ( project ) => project.id === message.id ) )
        focusProjectWithExplorer( message.id );

    if ( message.kind === 'chat' && state.conversations.some( ( item ) => item.id === message.id ) )
        openConversation( message.id );
}

/** The explorer's *Ask Mila about this*: the bar names the file or folder, for the person to say what they want. */
function askAbout( path )
{
    composer.prefill( 'About ' + path + ': ' );
}

/**
 * *New chat* ends the current one; the new chat is in no project, its focus coming with each message
 * (AssistantMasterSession.md 4.2, 5). From a chat the person goes back to the Workspace to begin it.
 */
function newConversation()
{
    send( { type: 'conversation.new' } );

    if ( state.place === 'chat' )
        dispatch( { type: 'place.open', place: 'workspace' } );

    changeSurface( { overlay: null, settingsOpen: false } );
    composer.focus();
}

/**
 * The sidebar's *New project* (AssistantInterface.md 4.1): a new chat in no project, begun from the bar, which says what
 * to tell Mila, who proposes the project.
 */
function askForProject()
{
    if ( state.place === 'chat' || state.place === 'project' )
        dispatch( { type: 'place.open', place: 'workspace' } );

    send( { type: 'conversation.new' } );
    dispatch( { type: 'project.ask' } );
    changeSurface( { overlay: null, settingsOpen: false } );
    composer.focus();
}


/**
 * What the bar sends (AssistantInterface.md 5.3): a reply in the open chat; elsewhere the next turn of the bar's
 * conversation, or the first of a new chat when the session holds one opened from a list. The attachments waiting
 * in the bar go with the new chat.
 */
function sendTurn( message, attachmentIds, focus = barProject( state ) )
{
    const text = typeof message === 'string' ? message : message.text;
    const pieces = typeof message === 'string' ? [ { source: 'typed', text } ] : message.pieces;

    // An earlier chat is only read: what is written there goes on in the current chat, which is shown again
    // (AssistantMasterSession.md 7). The setup's chat hands off to a new one (AssistantOnboarding.md 4.4).
    if ( state.viewing !== null )
        dispatch( { type: 'conversation.return' } );

    const mode = barMode( state );

    if ( mode === 'start' )
    {
        const waiting = state.attachments;

        send( { type: 'conversation.new' } );
        dispatch( { type: 'attachments.keep', attachments: waiting } );
    }

    const stream = streamIdentifier( state );

    // Where Mila looks: the project the input recognised in the message, else the project in focus, or none for
    // the Workspace. The conversation is one; the session turns it to the project (AssistantMasterSession.md 4.2).
    // Its pictures come before its words, and each piece of text says whether it was typed (Messages.md 5.2).
    const parts = [ ...attachmentIds.map( ( id ) => ( { type: 'image', attachment_id: id } ) ), ...pieces.map( ( piece ) => ( { type: 'text', ...piece } ) ) ];

    send( { type: 'turn.send', stream_id: stream, text, parts, attachment_ids: attachmentIds, focus } );
}

/**
 * The person asks Mila to fix a project's app that could not be drawn, in their words and in the project
 * (2026-12-16: a consumer is guided by one line and one button). Mila finds why by its app's check.
 */
function askMilaToFix( projectId )
{
    const project = state.projects.find( ( candidate ) => candidate.id === projectId );

    if ( project === undefined )
        return;

    sendTurn( appProblemLine( project.app ) + ' Please fix it.', [], projectId );
}

function stopTurn()
{
    const stream = streamIdentifier( state );

    send( { type: 'turn.stop', stream_id: stream } );
}

/** The chat a reply's notification named; one no longer stored opens nothing. */
function openNotified( identifier )
{
    if ( typeof identifier !== 'string' || isStarting( state ) || isWelcoming( state ) )
        return;

    if ( identifier === currentChatId() || state.conversations.some( ( item ) => item.id === identifier ) )
        openConversation( identifier );
}

/** Opens Settings at an area, or with none named at the one last shown. */
function openSettings( area )
{
    const settingsArea = area === undefined || area === null ? surface.settingsArea : area;

    changeSurface( { settingsOpen: true, settingsArea, overlay: null } );
}

function closeSettings()
{
    changeSurface( { settingsOpen: false } );
}

// A project's files read into records, each by its reader in a hidden frame (AssistantProjectApps.md 5, step 3).
const readerHolder = document.createElement( 'div' );

readerHolder.hidden = true;
document.body.append( readerHolder );

const readerFrames = createReaderFrames( {
    holder: readerHolder,
    send: ( message ) => transport.send( message ),
    readText: ( path ) => fetch( path ).then( ( response ) =>
    {
        if ( !response.ok )
            throw new Error( path + ' answered ' + response.status );

        return response.text();
    } ),
    log: ( text ) => dispatch( { type: 'log', level: 'warning', text } )
} );

// A project's app's calls on its data tools, answered by the session (step 3b).
const appCalls = createAppCalls( { send: ( message ) => transport.send( message ) } );

function readPageText( path )
{
    return fetch( path ).then( ( response ) =>
    {
        if ( !response.ok )
            throw new Error( path + ' answered ' + response.status );

        return response.text();
    } );
}

// A new version of a project's app, checked out of sight before the session writes it (step 4): its frame is laid out at
// a pane's size, since an app draws at the width it is given, but placed where nothing shows it.
const checkHolder = document.createElement( 'div' );

checkHolder.setAttribute( 'aria-hidden', 'true' );
checkHolder.style.cssText = 'position: fixed; left: -10000px; top: 0; width: 800px; height: 600px; overflow: hidden; pointer-events: none;';
document.body.append( checkHolder );

let kitForChecks = null;

const appChecks = createAppChecks( {
    holder: checkHolder,
    send: ( message ) => transport.send( message ),
    appCalls,
    kit: () =>
    {
        kitForChecks = kitForChecks ?? loadKit( readPageText );

        return kitForChecks;
    },
    context: ( width, height ) => hostContext( { theme: window.matchMedia( '(prefers-color-scheme: dark)' ).matches ? 'dark' : 'light',
        variables: themeValues( ( name ) => getComputedStyle( document.documentElement ).getPropertyValue( name ) ), width, height,
        locale: navigator.language, timeZone: Intl.DateTimeFormat().resolvedOptions().timeZone } ),
    version: () => state.about?.version ?? ''
} );

function onTransportMessage( message )
{
    if ( message.type === 'data.read' )
    {
        readerFrames.read( message );

        return;
    }

    if ( message.type === 'app.result' )
    {
        appCalls.received( message );

        return;
    }

    if ( message.type === 'app.check' )
    {
        appChecks.check( message );

        return;
    }

    if ( message.type === 'folder.chosen' )
    {
        folderChosen( message.path );

        return;
    }

    if ( message.type === 'licence.text' )
    {
        about.received( message );

        return;
    }

    if ( message.type === 'window.frame' )
    {
        showTitleBar( message.title_bar === 'page' );

        return;
    }

    if ( message.type === 'launch.open' )
    {
        openLaunched( message );

        return;
    }

    // A reply's notification clicked: its chat taken up at its home, as the line over the input takes it up.
    if ( message.type === 'notification.open' )
    {
        openNotified( message.id );

        return;
    }

    // A program's build not yet granted: the person is warned and asked before it runs (AssistantProjects.md 4.6.1).
    if ( message.type === 'program.grant_asked' )
    {
        programSheet.open( message );

        return;
    }

    dispatch( message );

    // A project's program that could not run beside Mila says why as any session error does; a chat's says it in its
    // reply (Apps/Assistant/AssistantWindowPrograms.md 5).
    if ( message.type === 'program.window_closed' && typeof message.problem === 'string' && message.project !== '' )
        dispatch( { type: 'error', text: message.name + ' could not run: ' + message.problem, during: null } );

    // The focused project's files changed: its records are brought up to date.
    if ( message.type === 'project.tree_changed' && state.place === 'project' && message.project === state.projectId )
        transport.send( { type: 'data.scan', project: message.project } );

    if ( message.type === 'projects.list' )
        projectsListed = true;

    if ( message.type === 'conversations.list' )
        conversationsListed = true;

    // A reply that ended while the person was away from it is told by the system when the window is not in front; the
    // window decides that, and shows nothing while it is.
    if ( message.type === 'turn.end' && state.replied !== null && state.replied === state.conversationId )
    {
        const other = otherChat( state );

        if ( other !== null && other.id === state.replied )
            transport.send( { type: 'reply.notify', id: other.id, title: other.title, where: other.where } );
    }

    // A chat Mila opened by asking opens once the reply that opened it has ended (5.2).
    if ( message.type === 'turn.end' && state.wentToChat !== null )
    {
        const identifier = state.wentToChat;

        dispatch( { type: 'went.chat_opened' } );
        openConversation( identifier );
    }

    if ( message.type === 'conversation.loaded' && revealStep !== null && revealStep.id === message.id )
        revealStep.loaded = true;
}

function decideTool( turnId, callId, decision, folder, place )
{
    const stream = streamIdentifier( state );
    const message = { type: 'turn.tool_decision', stream_id: stream, turn_id: turnId, call_id: callId, decision };

    if ( folder !== undefined )
        message.folder = folder;

    // One of the places the person was shown when several fit, by its view and id (AssistantInterface.md 5.2).
    if ( place !== undefined && place !== null )
        message.place = place;

    send( message );
}

/**
 * Mila asked for a folder (AssistantInterface.md 5.5): the window's picker chooses it, so the page never names a path
 * the person did not pick, and the choice is the call's answer.
 */
function chooseFolder( turnId, callId )
{
    folderFor = { turnId, callId };
    transport.send( { type: 'folder.choose' } );
}

/**
 * Another folder for a project, in place of the empty one Mila made for it (AssistantProjects.md 2.1), is chosen in
 * the window's picker.
 */
function chooseProjectFolder( projectId )
{
    folderFor = { project: projectId };
    transport.send( { type: 'folder.choose' } );
}

/** The New project sheet's own folder, in place of the one Mila would make, is chosen in the window's picker. */
function chooseSheetFolder()
{
    folderFor = { sheet: true };
    transport.send( { type: 'folder.choose' } );
}

/** A picker closed without a choice leaves the question waiting, and the project as it was. */
function folderChosen( path )
{
    const asking = folderFor;
    folderFor = null;

    if ( asking === null || typeof path !== 'string' || path.length === 0 )
        return;

    if ( asking.sheet === true )
    {
        newProjectSheet.chooseRoot( path );

        return;
    }

    if ( asking.project !== undefined )
    {
        const project = state.projects.find( ( candidate ) => candidate.id === asking.project );

        if ( project !== undefined && project.root?.path !== path )
            send( { type: 'project.update', id: project.id, root: { path } } );

        return;
    }

    decideTool( asking.turnId, asking.callId, 'allow_once', path );
}

/** The person's yes to the build they were shown; the session runs it only if it is still that build. */
function grantProgram( asked )
{
    send( { type: 'project.grant_program', project: asked.project, path: asked.path, identity: asked.identity } );
}

/** A link opens once the person has seen where it goes; the window opens it and the chat keeps that it did. */
function linkConfirmed( url )
{
    transport.send( { type: 'link.open', url } );
    transport.send( { type: 'conversation.link_opened', url } );
}

/**
 * What was made, in its drawer (AssistantInterface.md 4.9): a file named by the chat that wrote it and its path, or a
 * reply kept, by its chat and its place among the chat's messages.
 */
function openCreation( conversationId, made )
{
    const request = { type: 'creation.open', conversation_id: conversationId };

    if ( typeof made.path === 'string' )
        request.path = made.path;
    else
        request.message = made.message;

    send( request );
    changeSurface( { overlay: null } );
}

/** The page draws the window's title bar and the menu in it, on Windows (AssistantMenu.md 1); once, as the window says. */
function showTitleBar( drawn )
{
    if ( !drawn || surface.titleBar )
        return;

    titleBarElement.hidden = false;
    document.body.classList.add( 'has-title-bar' );
    menuBar.listen();
    changeSurface( { titleBar: true } );
}

/** What the menu shows from the window: whether the setup shows, and each view and whether it can (AssistantMenu.md 5). */
function menuShown( shown )
{
    const visible = ( view ) =>
    {
        const site = shown.layout.views[ view ];

        if ( site === null || site === undefined )
            return false;

        return shown.narrow ? shown.overlay === site : !shown.layout.sites[ site ].folded;
    };

    return {
        setup: isStarting( state ) || isWelcoming( state ),
        files: visible( 'explorer' ),
        filesHere: explorerRoot( state ) !== null,
        recent: recentItems()
    };
}

// Edit's items act on the field the person was in, which the menu gave focus back to, as Chromium's own do.
const editRoles = { undo: 'undo', redo: 'redo', cut: 'cut', copy: 'copy', paste: 'paste', 'select-all': 'selectAll' };

/** A menu item chosen: each does what its button or key already does (AssistantMenu.md 5). */
function menuChosen( id )
{
    if ( editRoles[ id ] !== undefined )
    {
        transport.send( { type: 'edit.do', role: editRoles[ id ] } );

        return;
    }

    if ( id.startsWith( 'recent-project:' ) )
    {
        focusProjectWithExplorer( id.slice( 'recent-project:'.length ) );

        return;
    }

    if ( id.startsWith( 'recent-chat:' ) )
    {
        openConversation( id.slice( 'recent-chat:'.length ) );

        return;
    }

    const commands = {
        'new-chat': () => newConversation(),
        'new-project': () => askForProject(),
        settings: () => openSettings( null ),
        exit: () => transport.send( { type: 'app.quit' } ),
        search: () => search.open(),
        files: () => foldView( 'explorer' ),
        'zoom-in': () => transport.send( { type: 'view.zoom', step: 'in' } ),
        'zoom-out': () => transport.send( { type: 'view.zoom', step: 'out' } ),
        'zoom-reset': () => transport.send( { type: 'view.zoom', step: 'reset' } ),
        'full-screen': () => transport.send( { type: 'window.full_screen' } ),
        about: () => about.open(),
        license: () => license.open()
    };

    commands[ id ]?.();
}

/** A shortcut's name in the keys of the computer the window runs on. */
function shortcutLabel( key )
{
    return ( onMac ? '⌘' : 'Ctrl ' ) + key;
}

const actions = {
    send,
    dispatch,
    changeSurface,
    toggleOverlay,
    foldView,
    moveView,
    resizeSite,
    splitSite,
    dockLayout: () => surface.layout,
    askAbout,
    rerender: scheduleRender,
    toggleExpanded,
    closeOverlay,
    openPlace,
    focusProject,
    focusProjectWithExplorer,
    previewProject,
    openWorkspacePanel,
    closeFile,
    startView,
    setStartView,
    codeStyle,
    setCodeStyle,
    openConversation,
    openConversationAt,
    newConversation,
    newProject: () => newProjectSheet.open(),
    askForProject,
    chooseProjectFolder,
    chooseSheetFolder,
    sendTurn,
    askMilaToFix,
    stopTurn,
    openSettings,
    closeSettings,
    openSearch: () => search.open(),
    openLicense: () => license.open(),
    openAbout: () => about.open(),
    decideTool,
    chooseFolder,
    linkConfirmed,
    grantProgram,
    openCreation,
    menuChosen,
    shortcutLabel,
    transmit: ( message ) => transport.send( message ),
    pathForFile: ( file ) => transport.pathForFile( file ),
    keepPicture: ( file ) => transport.keepPicture( file ),
    getState: () => state
};

const application = document.getElementById( 'app' );
const mainElement = document.getElementById( 'main' );
const paneScroller = document.getElementById( 'pane-scroll' );
const transcriptScroller = document.getElementById( 'transcript-scroll' );
const dockElement = document.getElementById( 'dock' );
const logElement = document.getElementById( 'log-drawer' );

const titleBarElement = document.getElementById( 'title-bar' );
const menuBar = createMenuBarView( titleBarElement, actions );
const navigatorView = createNavigatorView( document.getElementById( 'navigator' ), windowStorage(), actions );
const explorer = createExplorerView( document.getElementById( 'explorer' ), windowStorage(), actions );
const workspaceExplorer = createWorkspaceExplorerView( document.getElementById( 'workspace-explorer' ), windowStorage(), actions );
const sites = createSitesView( { left: document.getElementById( 'site-left' ), right: document.getElementById( 'site-right' ) },
    { explorer: document.getElementById( 'explorer' ), workspace: document.getElementById( 'workspace-explorer' ),
        properties: document.getElementById( 'properties' ) }, actions );
const header = createHeaderView( document.getElementById( 'header' ), actions );
const places = createPlacesView( paneScroller, document.getElementById( 'pane' ), actions );
const chatHead = createChatHeadView( document.getElementById( 'chat-head' ), actions );
const transcript = createTranscriptView( transcriptScroller, document.getElementById( 'transcript' ), actions );
const setup = createSetupView( document.getElementById( 'setup-layer' ), document.getElementById( 'setup-window' ), actions );
const dock = createDockView( document.getElementById( 'conversation-head' ), actions, windowStorage() );
const composer = createComposerView( document.getElementById( 'composer-area' ), mainElement, actions );
const settings = createSettingsView( document.getElementById( 'settings' ), actions );
const search = createSearchView( document.getElementById( 'search' ), actions );
const license = createLicenseView( document.getElementById( 'license-window' ), actions );
const about = createAboutView( document.getElementById( 'about-window' ), actions );
const linkSheet = createLinkView( document.getElementById( 'link-window' ), actions );
const programSheet = createProgramGrantView( document.getElementById( 'program-window' ), actions );
const newProjectSheet = createNewProjectView( document.getElementById( 'project-window' ), actions );
const development = createDevelopmentView( document.getElementById( 'development' ), transport.development, composer );
const log = createLogView( logElement, actions );
const fileView = createFileView( document.getElementById( 'file-view' ), actions );
const propertiesView = createPropertiesView( document.getElementById( 'properties' ), actions );
const projectAppView = createProjectAppView( document.getElementById( 'app-view' ), actions, appCalls );

/**
 * What the window shows: nothing while it cannot yet tell whether the first-run setup is due; the setup's sheet
 * alone; the screen asking for a model, in the workspace's place while none is loaded; the open chat; a project's app;
 * a place; or, on a place, the conversation with Mila in its stead, since the conversation is always in the main area
 * and never in a side panel (2026-12-12: the conversation is always in the main area, and the
 * chat's view becomes active).
 */
function paneMode()
{
    if ( isStarting( state ) )
        return 'starting';

    if ( isWelcoming( state ) )
        return 'setup';

    if ( state.place === 'workspace' && isAskingForModel( state ) )
        return 'model';

    // A file opened from anywhere is shown over the place, which stays the place the person is in.
    if ( state.creation !== null )
        return 'file';

    // A project with an app opens on it (AssistantProjectApps.md 4.1).
    if ( shownApp( state ) !== null )
        return 'app';

    if ( state.place === 'chat' )
        return 'chat';

    return conversationShowsExchange( state ) ? 'conversation' : 'place';
}

/**
 * Whether the conversation shows in the main area beside a project's app: the app above it, the conversation below
 * (the same day: the app and the input share the main area, top and bottom). With no exchange the app has the area, and the input is at its foot.
 */
function conversationUnderApp( mode )
{
    return mode === 'app' && conversationShowsExchange( state );
}

/**
 * The surface as the sites draw it. The Navigator's panel is the Project Explorer in a project and the Workspace
 * Explorer in none (AssistantWorkspaceNodes.md 5.1), `workspace` saying which; a project with no folder has no panel
 * and takes no room (walk 17, 2026-11-29), and a narrow window's emptied site does not slide over the pane.
 */
function shownSurface()
{
    let layout = surface.layout;
    const workspace = workspaceExplorerShown();

    if ( explorerRoot( state ) === null && !workspace )
        layout = withoutView( layout, 'explorer' );

    // Properties tells of the file open over the place, so it shows only while one is (walk 24, 2026-11-30).
    if ( state.creation === null )
        layout = withoutView( layout, 'properties' );

    if ( layout === surface.layout && !workspace )
        return surface;

    const overlay = surface.overlay !== null && siteViews( layout, surface.overlay ).length === 0 ? null : surface.overlay;

    return { ...surface, layout, overlay, workspace };
}

// The conversation that has shown so far, so that when it comes to show it opens at its latest turn.
let conversationWasShown = false;

function render()
{
    renderPending = false;

    // The focused project's app is asked of the session once; a session that has none for it says so.
    const appProject = projectAppToAsk( state );

    if ( appProject !== null )
        send( { type: 'app.open', project: appProject } );

    const mode = paneMode();

    // The conversation shows in the main area: as the area itself on a place, or below a project's app.
    const conversationShown = mode === 'conversation' || conversationUnderApp( mode );

    application.dataset.mode = mode;
    application.classList.toggle( 'conversing', conversationUnderApp( mode ) );
    const shown = shownSurface();

    application.classList.toggle( 'overlay-left', shown.narrow && shown.overlay === 'left' );
    application.classList.toggle( 'overlay-right', shown.narrow && shown.overlay === 'right' );
    application.classList.toggle( 'busy', isBusy( state ) );

    const welcoming = mode === 'setup' || mode === 'starting';

    // The window gives a setup assistant's menus while the setup shows, and while the empty window may lead to it.
    if ( welcoming !== setupShown )
    {
        setupShown = welcoming;
        transport.send( { type: 'setup.showing', showing: welcoming } );
    }

    // The window lists them in the taskbar's or the Dock's menu (AssistantMenu.md 10): not while the setup shows, nor
    // before the session has listed both, which would empty the menu at every launch.
    const recent = welcoming || !projectsListed || !conversationsListed ? null : recentItems();
    const recentText = recent === null ? null : JSON.stringify( recent );

    if ( recentText !== null && recentText !== sentRecent )
    {
        sentRecent = recentText;
        transport.send( { type: 'launch.recents', ...recent } );
    }

    if ( state.place !== shownPlace )
    {
        places.reset();
        paneScroller.scrollTop = 0;
        shownPlace = state.place;
    }

    // A conversation that comes to show starts at its latest turn.
    const moved = conversationShown && !conversationWasShown;

    conversationWasShown = conversationShown;

    if ( surface.titleBar )
        menuBar.render( menuDefinition( menuShown( shown ) ) );

    sites.render( shown );
    applyStartView();
    navigatorView.render( state );
    explorer.render( state, surface );
    workspaceExplorer.render( state, shown );
    header.render( state, shown );
    places.render( state );
    chatHead.render( state );
    transcript.render( state, surface );
    setup.render( state );
    dock.render( state );
    composer.render( state, surface );
    settings.render( state, surface );
    log.render( state, surface );
    fileView.render( state );
    propertiesView.render( state );
    projectAppView.render( state, mode === 'app' );

    // A moved transcript starts again at its latest turn.
    if ( moved )
        transcriptScroller.scrollTop = transcriptScroller.scrollHeight;

    // A session opened from a step of its plan shows where the step began; a step it holds no record of opens it at
    // its latest turn, as any session opens.
    if ( revealStep !== null && revealStep.loaded && state.place === 'chat' && state.conversationId === revealStep.id )
    {
        const block = stepStartBlock( state.transcript, revealStep.step );

        revealStep = null;

        if ( block !== null )
            transcript.reveal( block );
    }

    document.getElementById( 'composer-area' ).hidden = mode === 'setup' || mode === 'model';

    logElement.hidden = logElement.hidden || !( mode === 'chat' || conversationShown );
}

// The bar has its own strip below the pane (5.1), so a bar that grows, the log opening or a long message, shortens
// the chat above it, which keeps to its latest turn.
const dockSize = new ResizeObserver( () => transcript.keepToEnd() );

dockSize.observe( dockElement );

function onNarrowChange( event )
{
    changeSurface( { narrow: event.matches, overlay: null } );
}

function isShortcut( event, key )
{
    return event[ commandKey ] && !event[ otherKey ] && !event.shiftKey && !event.altKey && event.key.toLowerCase() === key;
}

function isShiftShortcut( event, key )
{
    return event[ commandKey ] && !event[ otherKey ] && event.shiftKey && !event.altKey && event.key.toLowerCase() === key;
}

/** The View item a zoom or full screen key is, or null: Ctrl with =, + or -, Ctrl+0, and F11. */
function windowKey( event )
{
    if ( event.key === 'F11' && !event.ctrlKey && !event.altKey && !event.shiftKey && !event.metaKey )
        return 'full-screen';

    if ( !event[ commandKey ] || event[ otherKey ] || event.altKey )
        return null;

    if ( event.key === '=' || event.key === '+' )
        return 'zoom-in';

    if ( event.key === '-' )
        return 'zoom-out';

    return event.key === '0' && !event.shiftKey ? 'zoom-reset' : null;
}

function onKeyDown( event )
{
    const shortcut = isShortcut( event, 'n' ) || isShortcut( event, ',' ) || isShortcut( event, 'k' ) || isShortcut( event, 'b' )
        || isShiftShortcut( event, 'e' );

    // The setup's panes are the one way forward: no new conversation, Search or Settings beside them, nor before them.
    if ( ( isStarting( state ) || isWelcoming( state ) ) && shortcut )
    {
        event.preventDefault();

        return;
    }

    if ( isShortcut( event, 'n' ) )
    {
        event.preventDefault();
        newConversation();

        return;
    }

    if ( isShortcut( event, ',' ) )
    {
        event.preventDefault();
        openSettings( null );

        return;
    }

    if ( isShortcut( event, 'k' ) )
    {
        event.preventDefault();
        search.open();

        return;
    }

    // Ctrl+B, the sidebar's key until the Navigator, folds the project's panel as Ctrl+Shift+E does.
    if ( isShortcut( event, 'b' ) || isShiftShortcut( event, 'e' ) )
    {
        event.preventDefault();
        foldView( 'explorer' );

        return;
    }

    // View's zoom and full screen keys, where the page's menu shows them (AssistantMenu.md 5).
    if ( surface.titleBar && windowKey( event ) !== null )
    {
        event.preventDefault();
        menuChosen( windowKey( event ) );

        return;
    }

    if ( event.key !== 'Escape' )
        return;

    // Search, the licence, About, a link's sheet, a program's sheet and New project are dialogs, which Esc closes itself.
    if ( search.isOpen() || license.isOpen() || about.isOpen() || linkSheet.isOpen() || programSheet.isOpen() || newProjectSheet.isOpen() )
        return;

    // Settings is over everything, so Esc closes it before it stops a reply.
    if ( surface.settingsOpen )
    {
        event.preventDefault();
        closeSettings();

        return;
    }

    // A file open over the place goes back to the place.
    if ( state.creation !== null )
    {
        closeFile();

        return;
    }

    // Looking at another chat stops nothing in the active one (4.7).
    if ( isBusy( state ) && state.viewing === null )
    {
        stopTurn();

        return;
    }

    // The conversation risen over the place folds back to it (AssistantMasterSession.md 7).
    if ( conversationShowsExchange( state ) && surface.overlay === null )
    {
        event.preventDefault();
        dispatch( { type: 'conversation.fold' } );

        return;
    }

    closeOverlay();
}

/**
 * A link in model text never navigates the page: its sheet shows where it goes, and the window opens it in the system
 * browser once the person says so.
 */
function onLinkActivate( event )
{
    // A link to a heading in the same document scrolls to it, within the document it is in.
    const inside = event.target.closest( '[data-anchor-link]' );

    if ( inside !== null && ( event.type !== 'keydown' || event.key === 'Enter' ) )
    {
        event.preventDefault();

        const container = inside.closest( '.markdown' );
        const heading = container?.querySelector( '[data-anchor="' + CSS.escape( inside.dataset.anchorLink ) + '"]' ) ?? null;

        heading?.scrollIntoView( { block: 'start', behavior: 'smooth' } );

        return;
    }

    const link = event.target.closest( '[data-url]' );

    if ( link === null )
        return;

    if ( event.type === 'keydown' && event.key !== 'Enter' )
        return;

    event.preventDefault();
    linkSheet.open( link.dataset.url );
}

const scrim = document.querySelector( '.scrim' );

scrim.addEventListener( 'click', closeOverlay );
narrowQuery.addEventListener( 'change', onNarrowChange );
document.addEventListener( 'keydown', onKeyDown );
document.addEventListener( 'click', onLinkActivate );
document.addEventListener( 'keydown', onLinkActivate );
transport.onMessage( onTransportMessage );

development.render();
render();

send( { type: 'ready' } );

// The readers the page runs, so the session knows which files it can make records of.
transport.send( { type: 'data.readers', readers: readersOffered() } );

// The kit the page puts into apps, and its description for the model, which read_app gives (step 4).
readPageText( 'app-kit/description.md' )
    .then( ( description ) => transport.send( { type: 'app.kit', version: kitVersion, description } ) )
    .catch( ( error ) => dispatch( { type: 'log', level: 'error', text: 'The kit\'s description could not be read: ' + error.message } ) );
