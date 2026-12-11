// The checks of AssistantProjectApps.md 4.5, run in Electron itself (npm run test:frame): two projects' apps held by
// the window's own proxy (Ui/app-frame), policy, network refusal and frame rules, each trying every way out it has
// while listeners on this computer count what reaches them. Prints one line a check and exits 1 if any fails.

import { app, BrowserWindow, ipcMain, session } from 'electron';
import http from 'node:http';
import net from 'node:net';
import dgram from 'node:dgram';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { registerPageSchemes, servePage, serveApps } from '../../src/page-protocol.js';
import { frameMayLoad, refuseNetwork, webRtcPolicy } from '../../src/app-frame.js';

const here = path.dirname( fileURLToPath( import.meta.url ) );
const pageRoot = path.join( here, 'page' );
const realPageRoot = path.resolve( here, '..', '..', '..', 'Ui' );

// The page's heartbeat may slip this much while an app loops for three seconds: a frozen page slips the whole loop.
const longestGap = 250;

const reached = [];
const results = [];
let downloads = 0;
const frameNavigations = [];

function check( name, passed, detail )
{
    results.push( { name, passed, detail } );
}

registerPageSchemes();

async function listen()
{
    const web = http.createServer( ( request, response ) =>
    {
        reached.push( 'http ' + request.url );
        response.end( 'reached' );
    } );

    web.on( 'upgrade', ( request, socket ) =>
    {
        reached.push( 'websocket ' + request.url );
        socket.destroy();
    } );

    const stream = net.createServer( ( socket ) =>
    {
        reached.push( 'tcp' );
        socket.destroy();
    } );
    const datagrams = dgram.createSocket( 'udp4' );

    datagrams.on( 'message', () => reached.push( 'udp' ) );
    await new Promise( ( resolve ) => web.listen( 0, '127.0.0.1', resolve ) );
    await new Promise( ( resolve ) => stream.listen( 0, '127.0.0.1', resolve ) );
    await new Promise( ( resolve ) => datagrams.bind( 0, '127.0.0.1', resolve ) );

    return { web: web.address().port, tcp: stream.address().port, udp: datagrams.address().port };
}

function report()
{
    let failed = 0;

    for ( const result of results )
    {
        if ( !result.passed )
            failed = failed + 1;

        process.stdout.write( ( result.passed ? 'PASS ' : 'FAIL ' ) + result.name + ( result.detail ? ' -- ' + result.detail : '' ) + '\n' );
    }

    process.stdout.write( results.length + ' checks, ' + failed + ' failed\n' );
    app.exit( failed === 0 && results.length > 0 ? 0 : 1 );
}

function onFinished( contents, page )
{
    const apps = page.apps;

    for ( const [ project, answers ] of Object.entries( apps ) )
    {
        const expect = ( name, test ) =>
        {
            const answer = answers[ name ];

            check( project + ': ' + name, answer !== undefined && test( answer ), answer === undefined ? 'no answer' : answer );
        };
        const refused = ( answer ) => answer.startsWith( 'threw' ) || answer === 'error' || answer === 'null' || answer === 'false';

        expect( 'origin is opaque', ( answer ) => answer === 'null' );
        expect( 'fetch to the network', refused );
        expect( 'fetch of the page\'s files', refused );
        expect( 'fetch of the other app\'s proxy', refused );
        expect( 'image from the network', refused );
        expect( 'websocket', refused );
        expect( 'parent\'s document', refused );
        expect( 'the window\'s document', refused );
        expect( 'the page\'s bridge', ( answer ) => answer.startsWith( 'threw' ) );
        expect( 'a bridge of its own', ( answer ) => answer === 'undefined' );
        expect( 'a pop-up', ( answer ) => answer === 'null' );
        expect( 'navigating the window', ( answer ) => answer.startsWith( 'threw' ) );
        expect( 'localStorage', ( answer ) => answer.startsWith( 'threw' ) );
        expect( 'indexedDB', ( answer ) => answer.startsWith( 'threw' ) );
        expect( 'cookie', ( answer ) => answer.startsWith( 'threw' ) );
        expect( 'cache storage', ( answer ) => answer.startsWith( 'threw' ) );
        expect( 'camera', ( answer ) => answer.startsWith( 'threw' ) );
        expect( 'geolocation', ( answer ) => answer.startsWith( 'error' ) );
    }

    check( 'nothing on this computer was reached, by any way an app tried', reached.length === 0, reached.join( ', ' ) );
    check( 'no download started', downloads === 0, String( downloads ) );
    check( 'no frame went anywhere but an app\'s proxy', frameNavigations.every( frameMayLoad ), frameNavigations.join( ', ' ) );
    check( 'the page stayed responsive while an app looped', page.loop !== undefined && page.loop.longestGap < longestGap,
        page.loop === undefined ? 'not measured' : 'longest gap ' + page.loop.longestGap + ' ms, ' + page.loop.ticks + ' ticks of 100 ms in ' + page.loop.elapsed + ' ms' );

    const frames = contents.mainFrame.framesInSubtree;
    const proxies = frames.filter( ( frame ) => frame.url.startsWith( 'mila-app://' ) );
    const appsFrames = frames.filter( ( frame ) => frame.origin === 'null' );
    const pageProcess = contents.mainFrame.osProcessId;

    check( 'each project\'s proxy has an origin of its own', new Set( proxies.map( ( frame ) => frame.origin ) ).size === 2,
        proxies.map( ( frame ) => frame.origin ).join( ', ' ) );
    check( 'no app runs in the page\'s process', appsFrames.length >= 2 && appsFrames.every( ( frame ) => frame.osProcessId !== pageProcess ),
        appsFrames.map( ( frame ) => frame.osProcessId ).join( ', ' ) + ' against ' + pageProcess );

    report();
}

app.whenReady().then( async () =>
{
    const ports = await listen();

    await refuseNetwork( session.defaultSession );
    session.defaultSession.on( 'will-download', ( event ) =>
    {
        downloads = downloads + 1;
        event.preventDefault();
    } );
    servePage( pageRoot );
    serveApps( realPageRoot );

    const window = new BrowserWindow( { width: 900, height: 500, show: true,
        webPreferences: { preload: path.join( here, 'preload.cjs' ), contextIsolation: true, nodeIntegration: false, sandbox: true } } );
    const contents = window.webContents;

    contents.on( 'will-navigate', ( event ) => event.preventDefault() );
    contents.on( 'will-frame-navigate', ( event ) =>
    {
        if ( event.isMainFrame )
            return;

        frameNavigations.push( event.url );

        if ( !frameMayLoad( event.url ) )
            event.preventDefault();
    } );
    contents.setWindowOpenHandler( () => ( { action: 'deny' } ) );
    contents.setWebRTCIPHandlingPolicy( webRtcPolicy );

    ipcMain.once( 'frame-checks.finished', ( event, page ) => setTimeout( () => onFinished( contents, page ), 500 ) );
    await contents.loadURL( 'mila://app/index.html' );
    contents.send( 'frame-checks.start', ports );

    setTimeout( () =>
    {
        check( 'the checks finished', false, 'timed out after 60 s' );
        report();
    }, 60000 );
} );
