// The proxy of MCP Apps' web hosts (AssistantProjectApps.md 4.5, 8), on the project's own origin
// mila-app://<project id>/: it holds the app in an inner frame with scripts and nothing else, under the policy its own
// page was served with, and passes MCP Apps' messages between the app and Mila's page. It starts none of its own but
// saying it is ready, and passes on none of the sandbox's own from either side.

const pageOrigin = 'mila://app';
const sandboxMethods = 'ui/notifications/sandbox-';

let inner = null;

function isMessage( data )
{
    return data !== null && typeof data === 'object' && data.jsonrpc === '2.0';
}

function isSandboxMethod( data )
{
    return typeof data.method === 'string' && data.method.startsWith( sandboxMethods );
}

/** The app, once: a new version of it is a new proxy, so nothing of the old one is left in the frame. */
function load( html )
{
    if ( inner !== null || typeof html !== 'string' )
        return;

    inner = document.createElement( 'iframe' );
    inner.setAttribute( 'sandbox', 'allow-scripts' );
    inner.title = 'The project\'s app';
    inner.srcdoc = html;
    document.body.append( inner );
}

function onMessage( event )
{
    const data = event.data;

    if ( !isMessage( data ) )
        return;

    if ( event.source === window.parent && event.origin === pageOrigin )
    {
        if ( data.method === sandboxMethods + 'resource-ready' )
        {
            load( data.params?.html );

            return;
        }

        if ( inner !== null && !isSandboxMethod( data ) )
            inner.contentWindow.postMessage( data, '*' );

        return;
    }

    if ( inner !== null && event.source === inner.contentWindow && !isSandboxMethod( data ) )
        window.parent.postMessage( data, pageOrigin );
}

window.addEventListener( 'message', onMessage );
window.parent.postMessage( { jsonrpc: '2.0', method: sandboxMethods + 'proxy-ready', params: {} }, pageOrigin );
