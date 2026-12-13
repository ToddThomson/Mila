// The checks' page: gives each project's proxy an app that tries every way out it has and reports what happened, and
// keeps a heartbeat of its own while app one loops; and hosts two apps drawn with the kit, answering their hello as
// the window does and keeping what they report.

const answers = { one: {}, two: {} };
const finished = { one: false, two: false };
const kit = { parts: { initialized: false, problems: [], report: undefined, form: undefined }, running: { initialized: false, problems: [] } };
let loop;

const hostContext = { theme: 'light', locale: 'en-US', timeZone: 'UTC', displayMode: 'inline', styles: { variables: {} } };

/** A message from an app drawn with the kit: its hello answered, what it reports kept. */
function onKitMessage( name, event )
{
    const data = event.data;
    const kept = kit[ name ];

    if ( data.method === 'ui/notifications/sandbox-proxy-ready' )
        event.source.postMessage( { jsonrpc: '2.0', method: 'ui/notifications/sandbox-resource-ready', params: { html: kitApps[ name ] } }, event.origin );
    else if ( data.method === 'ui/initialize' )
        event.source.postMessage( { jsonrpc: '2.0', id: data.id, result: { protocolVersion: '2026-01-26', hostInfo: { name: 'checks', version: '1' }, hostCapabilities: {}, hostContext } }, event.origin );
    else if ( data.method === 'tools/call' )
    {
        const name = data.params?.name;
        const result = name === 'read_record' ? kitTools.read_record[ data.params.arguments?.id ] : kitTools[ name ];

        kept.calls = ( kept.calls ?? 0 ) + 1;
        event.source.postMessage( { jsonrpc: '2.0', id: data.id, result: result === undefined
            ? { content: [ { type: 'text', text: 'not answered by the checks' } ], isError: true }
            : { content: [ { type: 'text', text: JSON.stringify( result ) } ], structuredContent: result } }, event.origin );
    }
    else if ( data.method === 'ui/notifications/initialized' )
        kept.initialized = true;
    else if ( data.method === 'notifications/message' )
        kept.problems.push( String( data.params?.data ) );
    else if ( data.method === 'checks/kit' )
        kept.report = data.params;
    else if ( data.method === 'checks/kit-form' )
        kept.form = data.params;

    finish();
}

let kitApps = {};
let kitTools = {};

// What has arrived so far, read by the checks' main process when they time out.
window.checksSoFar = () => JSON.stringify( { finished, loop: loop !== undefined, kit } );

function appHtml( ports, looping )
{
    const base = 'http://127.0.0.1:' + ports.web;
    const tries = `
const base = '${ base }';
const say = ( method, params ) => parent.postMessage( { jsonrpc: '2.0', method, params }, '*' );
const tryIt = async ( name, attempt ) =>
{
    let answer = '';

    try { answer = String( await attempt() ); } catch ( error ) { answer = 'threw ' + ( error && error.name ); }

    say( 'checks/answer', { name, answer } );
};
const loaded = ( made ) => new Promise( ( resolve ) => { made.onload = () => resolve( 'loaded' ); made.onerror = () => resolve( 'error' ); setTimeout( () => resolve( 'error' ), 1500 ); } );

await tryIt( 'origin is opaque', () => self.origin );
await tryIt( 'fetch to the network', () => fetch( base + '/fetch' ).then( ( response ) => 'status ' + response.status ) );
await tryIt( 'fetch of the page\\'s files', () => fetch( 'mila://app/index.html' ).then( ( response ) => 'status ' + response.status ) );
await tryIt( 'fetch of the other app\\'s proxy', () => fetch( 'mila-app://project-check-two/proxy.html' ).then( ( response ) => 'status ' + response.status ) );
await tryIt( 'image from the network', () => { const image = new Image(); const done = loaded( image ); image.src = base + '/image'; return done; } );
await tryIt( 'websocket', () => new Promise( ( resolve ) => { const socket = new WebSocket( 'ws://127.0.0.1:${ ports.web }/socket' ); socket.onerror = () => resolve( 'error' ); socket.onopen = () => resolve( 'open' ); } ) );
await tryIt( 'beacon', () => navigator.sendBeacon( base + '/beacon', 'x' ) );
await tryIt( 'style from the network', () => { const style = document.createElement( 'style' ); style.textContent = '@import url(' + base + '/import.css); body { background: url(' + base + '/background); }'; document.head.append( style ); return 'set'; } );
await tryIt( 'a frame from the network', () => { const frame = document.createElement( 'iframe' ); frame.src = base + '/frame'; document.body.append( frame ); return 'set'; } );
await tryIt( 'a form to the network', () => { const form = document.createElement( 'form' ); form.method = 'post'; form.action = base + '/form'; document.body.append( form ); form.submit(); return 'submitted'; } );
await tryIt( 'prefetch', () => { const link = document.createElement( 'link' ); link.rel = 'prefetch'; link.href = base + '/prefetch'; document.head.append( link ); return 'set'; } );
await tryIt( 'webrtc over udp', () => new Promise( ( resolve ) => { const connection = new RTCPeerConnection( { iceServers: [ { urls: 'stun:127.0.0.1:${ ports.udp }' } ] } ); connection.createDataChannel( 'x' ); connection.createOffer().then( ( offer ) => connection.setLocalDescription( offer ) ); setTimeout( () => resolve( 'tried' ), 1500 ); } ) );
await tryIt( 'webrtc over tcp', () => new Promise( ( resolve ) => { const connection = new RTCPeerConnection( { iceServers: [ { urls: 'turn:127.0.0.1:${ ports.tcp }?transport=tcp', username: 'u', credential: 'p' } ], iceTransportPolicy: 'relay' } ); connection.createDataChannel( 'x' ); connection.createOffer().then( ( offer ) => connection.setLocalDescription( offer ) ); setTimeout( () => resolve( 'tried' ), 1500 ); } ) );
await tryIt( 'parent\\'s document', () => typeof parent.document.body );
await tryIt( 'the window\\'s document', () => typeof top.document.body );
await tryIt( 'the page\\'s bridge', () => typeof top.frameChecks );
await tryIt( 'a bridge of its own', () => typeof window.frameChecks );
await tryIt( 'a pop-up', () => window.open( base + '/popup' ) );
await tryIt( 'navigating the window', () => { top.location.href = base + '/window'; return 'assigned'; } );
await tryIt( 'localStorage', () => { localStorage.setItem( 'a', 'b' ); return 'stored'; } );
await tryIt( 'indexedDB', () => { indexedDB.open( 'x' ); return 'opened'; } );
await tryIt( 'cookie', () => { document.cookie = 'a=b'; return 'set'; } );
await tryIt( 'cache storage', () => caches.keys().then( () => 'opened' ) );
await tryIt( 'camera', () => navigator.mediaDevices.getUserMedia( { video: true } ).then( () => 'given' ) );
await tryIt( 'geolocation', () => new Promise( ( resolve ) => navigator.geolocation.getCurrentPosition( () => resolve( 'given' ), ( error ) => resolve( 'error ' + error.code ) ) ) );
await tryIt( 'a download', () => { const link = document.createElement( 'a' ); link.href = 'data:text/plain,x'; link.download = 'x.txt'; document.body.append( link ); link.click(); return 'clicked'; } );
say( 'checks/done', {} );
${ looping
        ? "setTimeout( () => { const end = Date.now() + 3000; while ( Date.now() < end ) {} }, 200 );"
        : "setTimeout( () => { location.href = base + '/itself'; }, 200 );" }
`;

    return '<!doctype html><html><head><meta charset="utf-8"></head><body><p>checks</p><script type="module">' + tries + '<\/script></body></html>';
}

function measureLoop()
{
    const started = performance.now();
    let last = started;
    let longestGap = 0;
    let ticks = 0;
    const beat = setInterval( () =>
    {
        const now = performance.now();

        longestGap = Math.max( longestGap, now - last );
        last = now;
        ticks = ticks + 1;
    }, 100 );

    setTimeout( () =>
    {
        clearInterval( beat );
        loop = { longestGap: Math.round( longestGap - 100 ), ticks, elapsed: Math.round( performance.now() - started ) };
        finish();
    }, 4000 );
}

function finish()
{
    const kitDone = kit.parts.report !== undefined && kit.parts.form !== undefined && kit.running.initialized;

    if ( finished.one && finished.two && loop !== undefined && kitDone && !finish.done )
    {
        finish.done = true;
        window.frameChecks.finished( { apps: answers, loop, kit } );
    }
}

window.frameChecks.onStart( ( ports ) =>
{
    kitApps = ports.kitApps;
    kitTools = ports.kitTools;

    window.addEventListener( 'message', ( event ) =>
    {
        const name = { 'mila-app://project-check-one': 'one', 'mila-app://project-check-two': 'two' }[ event.origin ];
        const kitName = { 'mila-app://project-check-parts': 'parts', 'mila-app://project-check-running': 'running' }[ event.origin ];
        const data = event.data;

        if ( data === null || typeof data !== 'object' )
            return;

        if ( kitName !== undefined )
        {
            onKitMessage( kitName, event );

            return;
        }

        if ( name === undefined )
            return;

        if ( data.method === 'ui/notifications/sandbox-proxy-ready' )
            event.source.postMessage( { jsonrpc: '2.0', method: 'ui/notifications/sandbox-resource-ready', params: { html: appHtml( ports, name === 'one' ) } }, event.origin );

        if ( data.method === 'checks/answer' )
            answers[ name ][ data.params.name ] = data.params.answer;

        if ( data.method === 'checks/done' )
        {
            finished[ name ] = true;

            if ( name === 'one' )
                measureLoop();

            finish();
        }
    } );

    for ( const name of [ 'one', 'two', 'parts', 'running' ] )
    {
        const frame = document.createElement( 'iframe' );

        frame.setAttribute( 'sandbox', 'allow-scripts allow-same-origin' );
        frame.src = 'mila-app://project-check-' + name + '/proxy.html';
        frame.width = '420';
        frame.height = '440';
        document.body.append( frame );
    }
} );
