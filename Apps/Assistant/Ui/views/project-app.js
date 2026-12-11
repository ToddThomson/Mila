// A project's app in the pane (AssistantProjectApps.md 4.1, 4.5): Mila's edge naming it, and the frame that holds it,
// on the project's own origin. The frame lives while its project is open with the same app, shown or not, and is
// torn down when either changes, so a redraw of the page never reloads it.

import { element, button } from '../dom.js';
import { currentProject, projectApp } from '../state.js';
import { createAppHost, hostContext, themeValues } from '../app-host.js';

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

export function createProjectAppView( root, actions )
{
    const edge = element( 'div', 'app-edge' );
    const holder = element( 'div', 'app-holder' );
    let live = null;

    root.append( edge, holder );

    function record( projectName, entry )
    {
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

    function start( project, app, version )
    {
        const frame = element( 'iframe', 'app-frame' );
        const started = { projectId: project.id, html: app.html, frame, host: null, size: containerSize() };
        const post = ( message ) => frame.contentWindow?.postMessage( message, proxyOrigin( project.id ) );
        const context = () =>
        {
            const theme = themeContext();

            return hostContext( { theme: theme.theme, variables: theme.styles.variables, width: started.size.width, height: started.size.height,
                locale: navigator.language, timeZone: Intl.DateTimeFormat().resolvedOptions().timeZone } );
        };

        started.host = createAppHost( { html: app.html, post, record: ( entry ) => record( project.name, entry ), context, version } );

        // The proxy is held as MCP Apps holds it, with scripts and its own origin; the app inside it has scripts only.
        frame.setAttribute( 'sandbox', 'allow-scripts allow-same-origin' );
        frame.title = project.name + '’s app';
        frame.src = proxyOrigin( project.id ) + '/proxy.html';
        live = started;
        holder.append( frame );
    }

    function renderEdge( project, app, shown )
    {
        const key = shown ? project.id + '\n' + project.name + '\n' + app.name : '';

        if ( edge.dataset.key === key )
            return;

        edge.dataset.key = key;
        edge.replaceChildren();

        if ( !shown )
            return;

        const naming = element( 'div', 'app-edge-name' );
        const page = button( 'button quiet', 'Project page', 'app-hide' );

        naming.append( element( 'span', 'eyebrow', 'App by Mila' ), element( 'span', 'app-edge-title', app.name === project.name ? project.name : project.name + ' · ' + app.name ) );
        edge.append( naming, page );
    }

    function onClick( event )
    {
        const target = event.target.closest( '[data-action]' );

        if ( target !== null && target.dataset.action === 'app-hide' )
            actions.dispatch( { type: 'app.hide' } );
    }

    edge.addEventListener( 'click', onClick );

    /** The open project's app, started, kept or torn down; drawn when @p shown. */
    function render( state, shown )
    {
        const project = currentProject( state );
        const app = projectApp( state );

        if ( project === null || app === null )
        {
            stop( 'The project was closed.' );
            renderEdge( null, null, false );

            return;
        }

        if ( live !== null && ( live.projectId !== project.id || live.html !== app.html ) )
            stop( live.projectId === project.id ? 'The app changed.' : 'Another project was opened.' );

        renderEdge( project, app, shown );

        // Started once it shows, so its first size is the pane's.
        if ( live === null && shown )
            start( project, app, state.about?.version ?? '' );
    }

    return { render };
}
