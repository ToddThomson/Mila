// A project's app in the pane (AssistantProjectApps.md 4.1, 4.5): Mila's edge naming it, and the frame that holds it,
// on the project's own origin. The frame lives while its project is open with the same app, shown or not, and is
// torn down when either changes, so a redraw of the page never reloads it.

import { element, button } from '../dom.js';
import { currentProject, projectApp, lastAppView, appFailed, appFailedWhole } from '../state.js';
import { createAppHost, hostContext, themeValues } from '../app-host.js';
import { appProblemLine, fixAppLabel } from '../format.js';
import { composeApp, kitServes, loadKit } from '../app-kit/compose.js';

const appScheme = 'mila-app';

function proxyOrigin( projectId )
{
    return appScheme + '://' + projectId;
}

const darkQuery = window.matchMedia( '(prefers-color-scheme: dark)' );

function pageVariable( name )
{
    return getComputedStyle( document.documentElement ).getPropertyValue( name );
}

function themeContext()
{
    return { theme: darkQuery.matches ? 'dark' : 'light', styles: { variables: themeValues( pageVariable ) } };
}

/** @p appCalls relays an app's data tool calls to the session (app-calls.js). */
export function createProjectAppView( root, actions, appCalls )
{
    const edge = element( 'div', 'app-edge' );
    const holder = element( 'div', 'app-holder' );
    let live = null;
    let kit = null;
    let lastRender = null;

    root.append( edge, holder );

    // The kit is read once; an app written with it waits for it, then the last render is done again.
    const readText = ( path ) => fetch( path ).then( ( response ) =>
    {
        if ( !response.ok )
            throw new Error( path + ' answered ' + response.status );

        return response.text();
    } );

    loadKit( readText ).then( ( files ) =>
    {
        kit = files;

        if ( lastRender !== null )
            render( ...lastRender );
    } ).catch( ( error ) => actions.dispatch( { type: 'log', level: 'error', text: 'The kit for projects’ apps could not be read: ' + error.message } ) );

    function record( project, entry )
    {
        const projectName = project.name;

        if ( entry.said !== undefined )
        {
            if ( entry.level === 'error' || entry.level === 'warning' )
                actions.dispatch( { type: 'log', level: 'warning', text: projectName + '’s app reported: ' + entry.said } );

            // What the kit could not draw: the app waits on the person, who can ask Mila to fix it.
            if ( entry.level === 'error' )
                actions.dispatch( { type: 'app.failed', project: project.id, whole: entry.logger === 'kit-app' } );

            return;
        }

        // Every message is recorded; only what was refused is worth a line in the log.
        if ( entry.problem === undefined )
            return;

        const said = entry.direction === 'in' ? 'sent' : 'was refused';
        const what = entry.method === null ? 'a message' : entry.method;

        actions.dispatch( { type: 'log', level: 'warning', text: projectName + '’s app ' + said + ' ' + what + ': ' + entry.problem } );
    }

    function containerSize()
    {
        return { width: Math.round( holder.clientWidth ), height: Math.round( holder.clientHeight ) };
    }

    function onMessage( event )
    {
        if ( live === null || event.source !== live.frame.contentWindow || event.origin !== proxyOrigin( live.projectId ) )
            return;

        live.host.receive( event.data );
    }

    function onTheme()
    {
        if ( live !== null )
            live.host.contextChanged( themeContext() );
    }

    const resize = new ResizeObserver( () =>
    {
        if ( live === null )
            return;

        const size = containerSize();

        if ( size.width === live.size.width && size.height === live.size.height )
            return;

        live.size = size;
        live.host.contextChanged( { containerDimensions: size } );
    } );

    window.addEventListener( 'message', onMessage );
    darkQuery.addEventListener( 'change', onTheme );
    resize.observe( holder );

    function stop( reason )
    {
        if ( live === null )
            return;

        const going = live;

        live = null;
        going.host.teardown( reason ).then( () => going.frame.remove() );
    }

    /** An app written for a newer kit than this page's: named, not shown. */
    function startUnserved( project, app )
    {
        const notice = element( 'p', 'app-notice', 'This app was written for a newer Mila Assistant, so it is not shown here.' );
        const host = { receive() {}, contextChanged() {}, teardown: () => Promise.resolve( false ) };

        live = { projectId: project.id, html: app.html, frame: notice, host, size: containerSize() };
        holder.append( notice );
    }

    function start( project, app, version )
    {
        if ( app.kit !== null && !kitServes( app.kit ) )
        {
            startUnserved( project, app );

            return;
        }

        const html = app.kit === null ? app.html : composeApp( app.html, kit );
        const frame = element( 'iframe', 'app-frame' );
        const started = { projectId: project.id, html: app.html, frame, host: null, size: containerSize() };
        const post = ( message ) => frame.contentWindow?.postMessage( message, proxyOrigin( project.id ) );
        const context = () =>
        {
            const theme = themeContext();

            return hostContext( { theme: theme.theme, variables: theme.styles.variables, width: started.size.width, height: started.size.height,
                locale: navigator.language, timeZone: Intl.DateTimeFormat().resolvedOptions().timeZone } );
        };

        // Mila in the loop (AssistantProjectApps.md 4.7): what the app says the person sees is kept for the project, and
        // when it opens again Mila shows it the page they were on.
        const onModelContext = ( told ) => actions.dispatch( { type: 'app.viewed', project: project.id, text: told.text, structured: told.structured } );
        const onRunning = () =>
        {
            const last = lastRender === null ? null : lastAppView( lastRender[ 0 ], project.id );

            if ( last !== null && typeof last.structured?.page === 'string' )
                started.host.show( { page: last.structured.page, params: last.structured.params ?? {} } );
        };

        // The project's data tools, answered by the session for this project alone (AssistantProjectApps.md 4.4).
        const onToolCall = ( tool, args ) => appCalls.call( project.id, tool, args );

        started.host = createAppHost( { html, post, record: ( entry ) => record( project, entry ), context, version, onModelContext,
            onRunning, onToolCall } );

        // The proxy is held as MCP Apps holds it, with scripts and its own origin; the app inside it has scripts only.
        frame.setAttribute( 'sandbox', 'allow-scripts allow-same-origin' );
        frame.title = project.name + '’s app';
        frame.src = proxyOrigin( project.id ) + '/proxy.html';
        live = started;
        holder.append( frame );
    }

    function renderEdge( project, app, shown, failed = false )
    {
        const key = shown ? project.id + '\n' + project.name + '\n' + app.name + '\n' + failed : '';

        if ( edge.dataset.key === key )
            return;

        edge.dataset.key = key;
        edge.replaceChildren();

        if ( !shown )
            return;

        const naming = element( 'div', 'app-edge-name' );
        const page = button( 'button quiet', 'Project page', 'app-hide' );

        naming.append( element( 'span', 'eyebrow', 'App by Mila' ), element( 'span', 'app-edge-title', app.name === project.name ? project.name : project.name + ' · ' + app.name ) );
        edge.append( naming );

        // A page that couldn't open says so in its place, the app's other pages still working; the one thing to do is
        // here. An app that drew nothing has the window's message and button in its place instead (renderFailure).
        if ( failed === 'part' )
            edge.append( fixButton( project, app ) );

        edge.append( page );
    }

    function fixButton( project, app )
    {
        const fix = button( 'button primary', fixAppLabel( app.name ), 'app-fix' );

        fix.dataset.project = project.id;

        return fix;
    }

    // In place of an app that drew nothing: what happened, then the one thing to do underneath, as the Workspace's
    // *Needs you* says it (Todd, 2026-12-16).
    const failure = element( 'div', 'app-failure' );

    failure.addEventListener( 'click', onClick );
    holder.append( failure );

    function renderFailure( project, app, whole )
    {
        failure.hidden = !whole;

        if ( live !== null && live.frame !== null )
            live.frame.hidden = whole;

        const key = whole ? project.id + '\n' + app.name : '';

        if ( failure.dataset.key === key )
            return;

        failure.dataset.key = key;
        failure.replaceChildren();

        if ( whole )
            failure.append( element( 'p', 'app-failure-line', appProblemLine( app.name ) ), fixButton( project, app ) );
    }

    function onClick( event )
    {
        const target = event.target.closest( '[data-action]' );

        if ( target !== null && target.dataset.action === 'app-hide' )
            actions.dispatch( { type: 'app.hide' } );

        if ( target !== null && target.dataset.action === 'app-fix' )
            actions.askMilaToFix( target.dataset.project );
    }

    edge.addEventListener( 'click', onClick );

    /** The focused project's app, started, kept or torn down; drawn when @p shown. */
    function render( state, shown )
    {
        lastRender = [ state, shown ];

        const project = currentProject( state );
        const app = projectApp( state );

        if ( project === null || app === null )
        {
            stop( 'The project was closed.' );
            renderEdge( null, null, false );
            failure.hidden = true;

            return;
        }

        if ( live !== null && ( live.projectId !== project.id || live.html !== app.html ) )
            stop( live.projectId === project.id ? 'The app changed.' : 'Another project was opened.' );

        renderEdge( project, app, shown, appFailedWhole( state, project.id ) ? 'whole' : appFailed( state, project.id ) ? 'part' : null );

        // Started once it shows, so its first size is the pane's, and once the kit is read if it was written with it.
        if ( live === null && shown && ( app.kit === null || kit !== null || !kitServes( app.kit ) ) )
            start( project, app, state.about?.version ?? '' );

        renderFailure( project, app, shown && appFailedWhole( state, project.id ) );
    }

    return { render };
}
