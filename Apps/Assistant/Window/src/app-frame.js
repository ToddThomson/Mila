// What holds a project's app (AssistantProjectApps.md 4.5): each project's app on an origin of its own,
// mila-app://<project id>/, whose only page is the proxy that holds the app in a frame with scripts and nothing else.
// No electron import, so its rules are tested in Node; main.js and page-protocol.js apply them.

export const appScheme = 'mila-app';

const proxyFiles = { '/proxy.html': 'proxy.html', '/proxy.js': 'proxy.js' };
const projectHost = /^project-[a-z0-9-]{1,80}$/;

/**
 * MCP Apps' default policy, with no exception an app can ask for: nothing from the network and no frame of its own,
 * images, media and fonts only as data. The proxy's document is served with it and the app's document, a srcdoc of the
 * proxy's, inherits it, so the app cannot write it away. 'self' is the proxy's own script.
 */
export const appFramePolicy = [
    "default-src 'none'",
    "script-src 'self' 'unsafe-inline'",
    "style-src 'unsafe-inline'",
    'img-src data:',
    'media-src data:',
    'font-src data:',
    "connect-src 'none'",
    "frame-src 'none'",
    "worker-src 'none'",
    "object-src 'none'",
    "form-action 'none'",
    "base-uri 'none'"
].join( '; ' );

/** The proxy for a project's app, or null for an id that names no project. */
export function appProxyUrl( projectId )
{
    if ( typeof projectId !== 'string' || !projectHost.test( projectId ) )
        return null;

    return appScheme + '://' + projectId + '/proxy.html';
}

/** The proxy's file a URL of the scheme names, `proxy.html` or `proxy.js`, or null: nothing else is served there. */
export function appFile( text )
{
    try
    {
        const parsed = new URL( text );

        if ( parsed.protocol !== appScheme + ':' || !projectHost.test( parsed.host ) || parsed.search !== '' )
            return null;

        return proxyFiles[ parsed.pathname ] ?? null;
    }
    catch
    {
        return null;
    }
}

/**
 * Whether a frame inside the page may go to a URL: only to an app's proxy, and the app's own document within it. The
 * policy already refuses the rest; this is the window's own refusal behind it.
 */
export function frameMayLoad( url )
{
    return appFile( url ) !== null || url === 'about:srcdoc' || url === 'about:blank';
}

/**
 * WebRTC is the one way out a content security policy does not close: measured on Electron 44, an app's frame reached a
 * listener on this computer over UDP, and over TCP once UDP was held to a proxy. So the window holds WebRTC to its proxy
 * and its proxy is an address on this computer where nothing is offered, loopback included; with both, nothing was
 * reached (AssistantProjectApps.md 4.5). Nothing in the window uses the network, which the session's process does for
 * it.
 */
export const webRtcPolicy = 'disable_non_proxied_udp';

export const refusingProxy = { mode: 'fixed_servers', proxyRules: 'socks5://127.0.0.1:9', proxyBypassRules: '<-loopback>' };

export async function refuseNetwork( windowSession )
{
    await windowSession.setProxy( refusingProxy );
}
