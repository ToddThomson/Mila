// Mila's window: starts the session, hosts the page, and relays messages between them
// unchanged, except link.open, folder.choose, licence.open, app.quit, setup.showing, launch.recents, reply.notify and the menu's
// edit.do, view.zoom and window.full_screen, which it handles itself, the session's path.reveal, which it
// acts on and never passes to the page, about and window.frame, which it sends the page when the page is ready, and launch.open,
// which it sends once the page has the session's lists, and notification.open, when the person clicks a reply's notification
// (MilaAssistant.md 6.2, AssistantMenu.md 3 and 10). The page reaches nothing else: no Node, no navigation, no new windows, no permissions but the
// clipboard. A project's app is held in a frame of the page that reaches only the page's messages (app-frame.js).

import { app, BrowserWindow, dialog, ipcMain, Menu, nativeTheme, Notification, powerMonitor, session, shell } from 'electron';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { createKeptPictures } from './kept-pictures.js';
import { registerPageSchemes, servePage, serveApps, isPageUrl, pageUrl } from './page-protocol.js';
import { frameMayLoad, refuseNetwork, webRtcPolicy } from './app-frame.js';
import { startSessionProcess } from './session-process.js';
import { licenceLocations, findLicences, describeLicences, readLicence } from './licences.js';
import { windowDataFolder } from './window-folder.js';
import { testWorkspaceRoot, testWorkspaceFolders, sessionArguments } from './test-workspace.js';
import { watchPage } from './page-reload.js';
import { createCaptureGuard } from './capture-guard.js';

const here = path.dirname( fileURLToPath( import.meta.url ) );
const windowRoot = path.resolve( here, '..' );
const pageRoot = app.isPackaged ? path.join( process.resourcesPath, 'Ui' ) : path.resolve( here, '..', '..', 'Ui' );
const iconPath = path.join( here, '..', 'icons', 'icon.png' );
const allowedPermissions = [ 'clipboard-sanitized-write' ];
const externalProtocols = [ 'https:', 'http:', 'mailto:' ];

// The page uses no network, so the window has no reason to look for a proxy on the person's network
// (AssistantInterface.md 5.7).
app.commandLine.appendSwitch( 'no-proxy-server' );

// In development, `--workspace <dir>` keeps the session, its new projects and the window's own data under one root, so
// a run touches none of the person's own; a packaged build has none (test-workspace.js).
const testRoot = testWorkspaceRoot( process.argv, app.isPackaged );
const testFolders = testRoot === null ? null : testWorkspaceFolders( testRoot );

if ( testFolders !== null )
{
    for ( const folder of Object.values( testFolders ) )
        fs.mkdirSync( folder, { recursive: true } );

    process.stderr.write( 'window: test workspace ' + testRoot + '\n' );
}

// Before ready, as Electron requires; its session data follows, and with it the lock that keeps one Mila at a time.
app.setPath( 'userData', testFolders === null ? windowDataFolder( process.platform, process.env, os.homedir() ) : testFolders.window );

// The installer's identity for the app (package.json's build.appId), which the taskbar's jump list is kept under; a
// Store package has its own, given by the package.
const appUserModelId = 'me.toddt.mila';

// The chats and projects listed in the taskbar's or the Dock's menu: each is at most this many.
const launchMenuMost = 5;

let mainWindow = null;

// Mila's window kept from screen capture while a program with a window runs beside it (Apps/Assistant/AssistantWindowPrograms.md 6).
const captureGuard = createCaptureGuard( ( hidden ) =>
{
    if ( mainWindow !== null && !mainWindow.isDestroyed() )
        mainWindow.setContentProtection( hidden );
} );

// Pictures pasted without a file, on their way to the session (Messages.md 8.1), and the folder of the session's chats.
const keptPictures = createKeptPictures( path.join( app.getPath( 'userData' ), 'Pasted' ) );
let chatsFolder = null;

let sessionProcess = null;
let pageReady = false;
let held = [];
let licences = [];

// The page opens on the first-run setup until it says otherwise (AssistantOnboarding.md 4.1).
let setupShowing = true;

// On Windows the page draws the title bar, with the menu in it, and the system its buttons over the page
// (AssistantMenu.md 1); macOS and Linux keep the system's title bar for now.
const pageTitleBar = process.platform === 'win32';
const titleBarHeight = 36;

// The title bar's colours, the page's --surface and --fg in each theme (Ui/styles.css), which follow the system's.
function titleBarOverlay()
{
    const dark = nativeTheme.shouldUseDarkColors;

    return { color: dark ? '#161920' : '#ffffff', symbolColor: dark ? '#e8e8ec' : '#17171a', height: titleBarHeight };
}

// The roles Edit's items ask for, done as Chromium's own on the field the page gave focus back to.
const editRoles = [ 'undo', 'redo', 'cut', 'copy', 'paste', 'selectAll' ];

// View's zoom: Chromium's levels, from a third of the size up to twice it.
const zoomStep = 0.5;
const zoomLeast = -3;
const zoomMost = 4;

function argumentValue( name )
{
    const prefix = name + '=';

    for ( let index = 0; index < process.argv.length; index = index + 1 )
    {
        const value = process.argv[ index ];

        if ( value.startsWith( prefix ) )
            return value.slice( prefix.length );

        if ( value === name && index + 1 < process.argv.length )
            return process.argv[ index + 1 ];
    }

    return null;
}

/**
 * The session the package carries, or in development the copy staged for it (Window/session), unless
 * MILA_SESSION names another program, started on the test workspace when there is one. --scenario <n> (or
 * --scenario=<n>) runs the mock instead; the mock is not packaged, so a packaged build ignores it.
 */
function readConfiguration()
{
    const scenario = app.isPackaged ? null : argumentValue( '--scenario' );
    const named = process.env.MILA_SESSION;
    const program = process.platform === 'win32' ? 'mila-session.exe' : 'mila-session';
    const carried = app.isPackaged ? path.join( process.resourcesPath, 'Session', program ) : path.resolve( here, '..', 'session', program );
    const sessionPath = named === undefined || named.length === 0 ? carried : named;
    const mockScript = path.join( pageRoot, 'mock', 'stdio.js' );

    return {
        scenario,
        sessionPath: scenario === null ? sessionPath : null,
        sessionArguments: sessionArguments( testFolders ),
        mockScript
    };
}

// ---- Launched on a chat or a project ---------------------------------------------------------

// The chat or project a launch from the taskbar's or the Dock's menu named, waiting until the page has the session's
// lists (AssistantMenu.md 10).
let launchWaiting = null;
let listsDelivered = false;

const storeIdentifier = /^(conversation|project)-[0-9]{14}-[0-9a-f]{6}$/;

/** `--open=chat:<id>` or `--open=project:<id>` among a launch's arguments, or null; any other value names nothing. */
function launchTarget( argv )
{
    const given = argv.find( ( value ) => typeof value === 'string' && value.startsWith( '--open=' ) );

    if ( given === undefined )
        return null;

    const [ kind, id ] = given.slice( '--open='.length ).split( ':' );

    if ( ( kind !== 'chat' && kind !== 'project' ) || typeof id !== 'string' || !storeIdentifier.test( id ) )
        return null;

    return { kind, id };
}

/** The arguments a launch menu's item starts Mila with: in development, Electron is given the app's folder first. */
function launchArguments( kind, id )
{
    const open = '--open=' + kind + ':' + id;

    return app.isPackaged ? open : '"' + app.getAppPath() + '" ' + open;
}

function releaseLaunch()
{
    if ( launchWaiting === null || !pageReady || !listsDelivered )
        return;

    const target = launchWaiting;

    launchWaiting = null;
    deliver( { v: 1, type: 'launch.open', kind: target.kind, id: target.id } );
}

function showWindow()
{
    if ( mainWindow === null || mainWindow.isDestroyed() )
        return;

    if ( mainWindow.isMinimized() )
        mainWindow.restore();

    mainWindow.show();
    mainWindow.focus();
}

// Kept until it is clicked or closed: a notification the collector takes is never shown or never answers its click.
const notifications = new Set();

/**
 * A reply that ended in a chat the person had moved away from, told by the system while the window is not in front
 * (2026-12-13: a chat left while busy can finish, and the person may want to go back to it).
 * The system's own notification on every platform: Windows' toasts, the macOS Notification Center and Linux's
 * notification service. A click brings the window up on the chat.
 */
function notifyReply( message )
{
    const shown = mainWindow !== null && !mainWindow.isDestroyed() && mainWindow.isFocused();

    if ( shown || !Notification.isSupported() || typeof message.id !== 'string' )
        return;

    const title = typeof message.title === 'string' && message.title.length > 0 ? message.title : 'New chat';
    const where = typeof message.where === 'string' ? message.where : '';
    const notification = new Notification( { title: 'Mila replied', body: where.length > 0 ? title + ' · ' + where : title,
        icon: iconPath, silent: false } );
    const done = () => notifications.delete( notification );

    notification.on( 'click', () =>
    {
        done();
        showWindow();
        deliver( { v: 1, type: 'notification.open', id: message.id } );
    } );
    notification.on( 'close', done );
    notifications.add( notification );
    notification.show();
}

function openTarget( target )
{
    showWindow();

    if ( target === null )
        return;

    launchWaiting = target;
    releaseLaunch();
}

/** Mila launched again while it runs: the window comes forward, on what the launch named, and no second Mila starts. */
function onSecondInstance( event, argv )
{
    openTarget( launchTarget( argv ) );
}

/**
 * The taskbar's jump list on Windows and the Dock's menu on macOS: the recent projects and chats the page sent
 * (AssistantMenu.md 10). Linux's launcher has no list that changes, so it has none yet. A test workspace's window
 * leaves both alone: their items open the person's own Mila.
 */
function setLaunchMenu( message )
{
    if ( testFolders !== null )
        return;

    const named = ( items ) => ( Array.isArray( items ) ? items : [] )
        .filter( ( item ) => item !== null && typeof item === 'object' && typeof item.id === 'string' && storeIdentifier.test( item.id ) )
        .slice( 0, launchMenuMost )
        .map( ( item ) => ( { id: item.id, name: typeof item.name === 'string' && item.name.length > 0 ? item.name : 'Untitled' } ) );
    const projects = named( message.projects );
    const chats = named( message.chats );

    if ( process.platform === 'win32' )
        setJumpList( projects, chats );

    if ( process.platform === 'darwin' )
        setDockMenu( projects, chats );
}

function setJumpList( projects, chats )
{
    // An item the person removed from the list may not be put back until the list is next set, or Windows leaves out
    // its whole category.
    const removed = new Set( app.getJumpListSettings().removedItems.map( ( item ) => item.args ) );
    const task = ( kind, item ) => ( { type: 'task', title: item.name, description: item.name, program: process.execPath,
        args: launchArguments( kind, item.id ), iconPath: process.execPath, iconIndex: 0 } );
    const category = ( name, kind, items ) => ( { type: 'custom', name,
        items: items.map( ( item ) => task( kind, item ) ).filter( ( item ) => !removed.has( item.args ) ) } );
    const categories = [ category( 'Projects', 'project', projects ), category( 'Chats', 'chat', chats ) ]
        .filter( ( entry ) => entry.items.length > 0 );

    app.setJumpList( categories.length === 0 ? null : categories );
}

function setDockMenu( projects, chats )
{
    const entry = ( kind, item ) => ( { label: item.name, click: () => openTarget( { kind, id: item.id } ) } );
    const template = [];

    if ( projects.length > 0 )
        template.push( { label: 'Projects', enabled: false }, ...projects.map( ( item ) => entry( 'project', item ) ) );

    if ( projects.length > 0 && chats.length > 0 )
        template.push( { type: 'separator' } );

    if ( chats.length > 0 )
        template.push( { label: 'Chats', enabled: false }, ...chats.map( ( item ) => entry( 'chat', item ) ) );

    app.dock.setMenu( Menu.buildFromTemplate( template ) );
}

// ---- Relay ---------------------------------------------------------------------------------

function deliver( message )
{
    if ( mainWindow === null || mainWindow.isDestroyed() )
        return;

    mainWindow.webContents.send( 'mila:message', message );

    // The session answers the page's ready with its lists, projects before chats; a launch's target opens after them.
    if ( message !== null && typeof message === 'object' && message.type === 'conversations.list' && !listsDelivered )
    {
        listsDelivered = true;
        releaseLaunch();
    }
}

/**
 * Events the session writes before the page has said ready are held, so a page that is still
 * loading misses nothing.
 */
function onSessionMessage( message )
{
    // Followed as the session says it, not as the page reads it, so a page still loading leaves nothing shown.
    captureGuard.observe( message );
    keptPictures.answered( message );

    // Where the chats are, for the pictures the page is served from them; the page never learns the path.
    if ( message !== null && typeof message === 'object' && message.type === 'chats.folder' )
    {
        chatsFolder = typeof message.location === 'string' && message.location.length > 0 ? message.location : null;

        return;
    }

    // A file or folder of a root shown in the system's file manager (AssistantProjects.md 4.1), named by the session,
    // which holds it inside the root; the page never names a path the window opens. It is shown, never opened.
    if ( message !== null && typeof message === 'object' && message.type === 'path.reveal' )
    {
        if ( typeof message.location === 'string' && message.location.length > 0 )
            shell.showItemInFolder( message.location );

        return;
    }

    if ( !pageReady )
    {
        held.push( message );

        return;
    }

    deliver( message );
}

function onSessionExit()
{
    const message = { v: 1, type: 'error', text: 'Mila stopped working unexpectedly. Close the window and open it again.', during: null };

    sessionProcess = null;

    // The session ended its programs as it went, or the host's pipe ended them as it broke.
    captureGuard.ended();
    onSessionMessage( message );
}

function openLink( url )
{
    let parsed = null;

    try
    {
        parsed = new URL( url );
    }
    catch
    {
        return;
    }

    if ( !externalProtocols.includes( parsed.protocol ) )
        return;

    const external = parsed.toString();
    shell.openExternal( external );
}

/**
 * The folder Mila asked for (AssistantInterface.md 5.5) comes from the system's own picker, so the page never names
 * a path the person did not choose.
 */
async function chooseFolder()
{
    const options = { title: 'Choose a folder for Mila', properties: [ 'openDirectory', 'createDirectory' ] };
    const choice = await dialog.showOpenDialog( mainWindow, options );
    const chosen = choice.canceled || choice.filePaths.length === 0 ? null : choice.filePaths[ 0 ];
    const message = { v: 1, type: 'folder.chosen', path: chosen };

    deliver( message );
}

/**
 * What the window knows and the session does not: who is signed in to this computer, by their login name, the
 * app's version, and the third-party licences it carries, for the person at the sidebar's foot and About Mila
 * Assistant (AssistantInterface.md 4.1).
 */
function aboutMessage()
{
    let userName = '';

    try
    {
        userName = os.userInfo().username;
    }
    catch
    {
        userName = '';
    }

    return { v: 1, type: 'about', user_name: userName, version: app.getVersion(), licences: describeLicences( licences ) };
}

/**
 * A licence the page names by its id: Chromium's opens in the system's browser, and every other's text is sent to
 * the page. An id the window did not give names nothing.
 */
async function openLicence( id )
{
    const entry = licences.find( ( candidate ) => candidate.id === id );

    if ( entry === undefined )
        return;

    if ( entry.opens === 'browser' )
    {
        const failure = await shell.openPath( entry.file );

        if ( failure.length > 0 )
            deliver( { v: 1, type: 'licence.text', id, text: null, problem: 'Mila could not open this license.' } );

        return;
    }

    const read = readLicence( entry );

    deliver( { v: 1, type: 'licence.text', id, text: read.text, problem: read.problem } );
}

function isFromPage( event )
{
    const frame = event.senderFrame;

    if ( mainWindow === null || frame === null || frame !== mainWindow.webContents.mainFrame )
        return false;

    return isPageUrl( frame.url );
}

function onPageMessage( event, message )
{
    if ( !isFromPage( event ) || message === null || typeof message !== 'object' || typeof message.type !== 'string' )
        return;

    if ( message.type === 'link.open' )
    {
        openLink( message.url );

        return;
    }

    if ( message.type === 'folder.choose' )
    {
        chooseFolder();

        return;
    }

    if ( message.type === 'licence.open' )
    {
        openLicence( message.id );

        return;
    }

    // Declining Mila's licence is quitting.
    if ( message.type === 'app.quit' )
    {
        app.quit();

        return;
    }

    if ( message.type === 'edit.do' || message.type === 'view.zoom' || message.type === 'window.full_screen' )
    {
        onMenuMessage( message );

        return;
    }

    if ( message.type === 'launch.recents' )
    {
        setLaunchMenu( message );

        return;
    }

    if ( message.type === 'setup.showing' )
    {
        setupShowing = message.showing === true;
        buildMenu();
        hideDevelopmentMenuBar();

        return;
    }

    if ( message.type === 'reply.notify' )
    {
        notifyReply( message );

        return;
    }

    if ( message.type === 'ready' )
    {
        pageReady = true;

        const waiting = held;
        held = [];

        deliver( aboutMessage() );
        deliver( { v: 1, type: 'window.frame', title_bar: pageTitleBar ? 'page' : 'system' } );

        for ( const waitingMessage of waiting )
            deliver( waitingMessage );

        releaseLaunch();
    }

    keptPictures.sent( message );

    if ( sessionProcess !== null )
        sessionProcess.send( message );
}

/** What the page's menu asks of the window: Edit on the focused field, the page's zoom, full screen (AssistantMenu.md 3). */
function onMenuMessage( message )
{
    if ( mainWindow === null || mainWindow.isDestroyed() )
        return;

    const contents = mainWindow.webContents;

    if ( message.type === 'edit.do' )
    {
        if ( editRoles.includes( message.role ) )
            contents[ message.role ]();

        return;
    }

    if ( message.type === 'view.zoom' )
    {
        const level = message.step === 'reset' ? 0 : contents.getZoomLevel() + ( message.step === 'in' ? zoomStep : -zoomStep );

        contents.setZoomLevel( Math.min( zoomMost, Math.max( zoomLeast, level ) ) );

        return;
    }

    mainWindow.setFullScreen( !mainWindow.isFullScreen() );
}

// ---- Window --------------------------------------------------------------------------------

/**
 * Release builds have no menu bar on Windows and Linux, so no menu shortcut opens developer
 * tools; macOS keeps the menus its shortcuts for copy and paste live in. While the first-run
 * setup shows, a setup assistant's menus: the application's and Edit (AssistantOnboarding.md 4.1).
 */
function buildMenu()
{
    // A development run on Windows keeps only the developer's keys, with no bar, so the page's menu is the one used.
    if ( !app.isPackaged && pageTitleBar )
    {
        Menu.setApplicationMenu( Menu.buildFromTemplate( [ { label: 'Development',
            submenu: [ { role: 'reload' }, { role: 'forceReload' }, { role: 'toggleDevTools' } ] } ] ) );

        return;
    }

    if ( !app.isPackaged )
        return;

    if ( process.platform !== 'darwin' )
    {
        Menu.setApplicationMenu( null );

        return;
    }

    const setup = [ { role: 'appMenu' }, { role: 'editMenu' } ];
    const template = setupShowing ? setup : [ ...setup, { role: 'windowMenu' } ];
    const menu = Menu.buildFromTemplate( template );
    Menu.setApplicationMenu( menu );
}

/**
 * A development run keeps Electron's menu for its shortcuts -- developer tools, reload, zoom -- with its bar hidden, so
 * the window looks as a release build's does on Windows and Linux; Alt shows the bar, except over
 * the first-run setup (AssistantOnboarding.md 4.1). macOS's menu bar is not the window's.
 */
function hideDevelopmentMenuBar()
{
    if ( app.isPackaged || process.platform === 'darwin' || mainWindow === null || mainWindow.isDestroyed() )
        return;

    // Auto-hide first: turned on while the bar shows, it would leave it showing. Where the page draws the menu, Alt is
    // the page's, so Electron's bar never shows.
    mainWindow.setAutoHideMenuBar( !setupShowing && !pageTitleBar );
    mainWindow.setMenuBarVisibility( false );
}

function denyNavigation( event )
{
    event.preventDefault();
}

/** A frame inside the page goes only to a project's app (AssistantProjectApps.md 4.5). */
function denyFrameNavigation( event )
{
    if ( !event.isMainFrame && !frameMayLoad( event.url ) )
        event.preventDefault();
}

function denyWindow()
{
    return { action: 'deny' };
}

/** Only the page itself is given a permission, never a frame inside it such as a project's app. */
function pageAsks( details )
{
    return details !== undefined && details.isMainFrame === true && isPageUrl( details.requestingUrl );
}

function onPermissionRequest( contents, permission, callback, details )
{
    const allowed = allowedPermissions.includes( permission ) && pageAsks( details );

    callback( allowed );
}

function onPermissionCheck( contents, permission, requestingOrigin, details )
{
    return allowedPermissions.includes( permission ) && pageAsks( details );
}

function createWindow()
{
    const preload = path.join( here, 'preload.cjs' );

    const webPreferences = {
        preload,
        contextIsolation: true,
        nodeIntegration: false,
        sandbox: true,
        devTools: !app.isPackaged,
        spellcheck: false
    };

    const options = {
        width: 1280,
        height: 800,
        // Holds the first-run setup's sheet, 620 by 500, with its margins (AssistantOnboarding.md 4.1).
        minWidth: 760,
        minHeight: 600,
        title: 'Mila Assistant',
        show: false,
        backgroundColor: nativeTheme.shouldUseDarkColors ? '#121215' : '#ffffff',
        webPreferences
    };

    // Windows and Linux take the window's icon from here; macOS takes it from the app bundle.
    if ( process.platform !== 'darwin' )
        options.icon = iconPath;

    if ( pageTitleBar )
    {
        options.titleBarStyle = 'hidden';
        options.titleBarOverlay = titleBarOverlay();
    }

    mainWindow = new BrowserWindow( options );
    mainWindow.setContentProtection( captureGuard.hidden() );
    hideDevelopmentMenuBar();

    const contents = mainWindow.webContents;
    const show = () => mainWindow.show();

    contents.on( 'will-navigate', denyNavigation );
    contents.on( 'will-redirect', denyNavigation );
    contents.on( 'will-frame-navigate', denyFrameNavigation );
    contents.setWebRTCIPHandlingPolicy( webRtcPolicy );
    contents.setWindowOpenHandler( denyWindow );
    mainWindow.once( 'ready-to-show', show );
    mainWindow.loadURL( pageUrl );

    // A development run shows a change to the page as soon as it is saved; the session goes on as it was.
    if ( !app.isPackaged )
    {
        const window = mainWindow;
        const stop = watchPage( pageRoot, () =>
        {
            if ( !window.isDestroyed() )
                window.webContents.reloadIgnoringCache();
        } );

        window.on( 'closed', stop );
    }
}

function startSession()
{
    const configuration = readConfiguration();
    const handlers = { onMessage: onSessionMessage, onExit: onSessionExit };

    sessionProcess = startSessionProcess( configuration, handlers );
}

/**
 * Quitting waits for the session to stop what it is doing and end, so an install lets go of the store and keeps what
 * arrived (AssistantOnboarding.md 4, step 4); one that has not ended in that time is ended with the window.
 */
const sessionStopMilliseconds = 5000;
let sessionStopped = false;

async function onBeforeQuit( event )
{
    if ( sessionStopped || sessionProcess === null )
        return;

    event.preventDefault();
    sessionStopped = true;

    const stopping = sessionProcess;
    sessionProcess = null;
    await stopping.stop( sessionStopMilliseconds );
    app.quit();
}

// ---- In use or not ---------------------------------------------------------------------------

/**
 * The session holds the model's memory while Mila is the application in use and lets it go when it is not
 * (Deployment.md 12.10); macOS says which. The screen locking, the user's session going inactive and the Mac
 * going to sleep all count as not in use.
 */
function tellSession( type )
{
    if ( sessionProcess !== null )
        sessionProcess.send( { v: 1, type } );
}

function onActive()
{
    tellSession( 'app.active' );
}

function onBackground()
{
    tellSession( 'app.background' );
}

function watchUse()
{
    app.on( 'did-become-active', onActive );
    app.on( 'did-resign-active', onBackground );
    powerMonitor.on( 'lock-screen', onBackground );
    powerMonitor.on( 'user-did-resign-active', onBackground );
    powerMonitor.on( 'suspend', onBackground );
}

async function onReady()
{
    // The jump list is kept under the identity the installer gave Mila's shortcuts; a Store package's is its own.
    if ( process.platform === 'win32' && app.isPackaged && !process.windowsStore )
        app.setAppUserModelId( appUserModelId );

    launchWaiting = launchTarget( process.argv );

    const locations = licenceLocations( app.isPackaged, process.platform, process.resourcesPath, process.execPath, windowRoot );

    licences = findLicences( locations );
    session.defaultSession.setPermissionRequestHandler( onPermissionRequest );
    session.defaultSession.setPermissionCheckHandler( onPermissionCheck );
    await refuseNetwork( session.defaultSession );
    servePage( pageRoot, () => chatsFolder );
    serveApps( pageRoot );
    buildMenu();

    // The window's buttons follow the page's colours as the system's theme changes.
    nativeTheme.on( 'updated', () =>
    {
        if ( pageTitleBar && mainWindow !== null && !mainWindow.isDestroyed() )
            mainWindow.setTitleBarOverlay( titleBarOverlay() );
    } );
    ipcMain.on( 'mila:send', onPageMessage );
    await keptPictures.empty();
    ipcMain.handle( 'mila:keep-picture', ( event, bytes ) => isFromPage( event ) ? keptPictures.keep( bytes ) : null );
    startSession();
    watchUse();
    createWindow();
}

function onAllClosed()
{
    app.quit();
}

// One Mila at a time, for one session and one model: a second launch hands what it names to the first and quits.
if ( !app.requestSingleInstanceLock() )
{
    app.quit();
}
else
{
    registerPageSchemes();
    app.on( 'second-instance', onSecondInstance );
    app.on( 'window-all-closed', onAllClosed );
    app.on( 'before-quit', onBeforeQuit );
    app.whenReady().then( onReady );
}
