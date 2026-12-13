// The checks of AssistantProjectApps.md 4.5, run in Electron itself (npm run test:frame): two projects' apps held by
// the window's own proxy (Ui/app-frame), policy, network refusal and frame rules, each trying every way out it has
// while listeners on this computer count what reaches them; and two apps drawn with the kit (Ui/app-kit) in the same
// frame. Prints one line a check and exits 1 if any fails.

import { app, BrowserWindow, ipcMain, session } from 'electron';
import http from 'node:http';
import net from 'node:net';
import dgram from 'node:dgram';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { registerPageSchemes, servePage, serveApps } from '../../src/page-protocol.js';
import { frameMayLoad, refuseNetwork, webRtcPolicy } from '../../src/app-frame.js';
import { readFile } from 'node:fs/promises';
import { composeApp, loadKit } from '../../../Ui/app-kit/compose.js';
import { runningApp, runningRecords, runningTools } from '../../../Ui/mock/apps/running.js';
import { answerDataTool } from '../../../Ui/mock/data-tools.js';

const here = path.dirname( fileURLToPath( import.meta.url ) );
const pageRoot = path.join( here, 'page' );
const realPageRoot = path.resolve( here, '..', '..', '..', 'Ui' );

// An app drawing every part of the kit (AssistantProjectApps.md 4.3), then saying what the frame holds: how many of
// each part, whether the kit's style took, and what its form gave when submitted.
const partsApp = String.raw`<!doctype html><html><head><meta charset="utf-8"></head><body><script>
const at = ( day ) => Date.UTC( 2026, 10, day );
const points = ( value ) => [ 1, 2, 3 ].map( ( day ) => ( { at: at( day ), value: value( day ) } ) );
const say = ( method, params ) => parent.postMessage( { jsonrpc: '2.0', method, params }, '*' );

kit.start( { name: 'Parts' }, ( root ) =>
{
    root.append(
        kit.figures( [ { label: 'A', value: 1.5, unit: 'km', change: 1 } ] ),
        kit.row(
            kit.section( 'Bars', kit.chart( { kind: 'bars', highlight: 'last', series: [ { name: 'B', points: points( ( day ) => day ) } ] } ) ),
            kit.section( 'Lines', kit.chart( { series: [ { name: 'One', points: points( ( day ) => day ) }, { name: 'Two', points: points( ( day ) => 4 - day ) } ] } ) ) ),
        kit.section( 'Route', kit.route( { points: [ [ 49.3, -123.1 ], [ 49.31, -123.1 ], [ 49.31, -123.12 ] ] } ) ),
        kit.section( 'Table', kit.table( { columns: [ { key: 'a', label: 'A', format: 'number' } ], rows: [ { a: 1 }, { a: 2 } ] } ) ),
        kit.section( 'List', kit.list( { items: [ { title: 'x', meta: 'y' } ] } ) ),
        kit.section( 'Form', kit.form( { fields: [ { name: 'n', label: 'N', type: 'number' } ], onSubmit: ( values ) => say( 'checks/kit-form', values ) } ) ) );
} ).then( () =>
{
    const count = ( selector ) => document.querySelectorAll( selector ).length;
    const form = document.querySelector( '.kit-form' );

    form.querySelector( 'input' ).value = '7';
    form.querySelector( 'button' ).click();
    say( 'checks/kit', { figures: count( '.kit-figure' ), charts: count( '.kit-chart svg' ), bars: count( '.kit-bar' ), lines: count( '.kit-line' ),
        routes: count( '.kit-route' ), rows: count( '.kit-table tbody tr' ), items: count( '.kit-list-item' ),
        styled: getComputedStyle( document.querySelector( '.kit-section' ) ).borderTopLeftRadius } );
} );
</script></body></html>`;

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

    const kit = page.kit;
    const drew = kit.parts.report;
    const expected = { figures: 1, charts: 2, bars: 3, lines: 2, routes: 1, rows: 2, items: 1 };

    check( 'the kit draws every part in an app\'s frame, under its policy', drew !== undefined
        && Object.entries( expected ).every( ( [ part, count ] ) => drew[ part ] === count ) && kit.parts.problems.length === 0,
        drew === undefined ? 'no report' : JSON.stringify( drew ) + ( kit.parts.problems.length > 0 ? ' ' + kit.parts.problems.join( '; ' ) : '' ) );
    check( 'the kit\'s style holds in the frame', drew !== undefined && drew.styled === '10px', drew === undefined ? 'no report' : 'section corner ' + drew.styled );
    check( 'a kit form gives its values to the app, and sends nothing', JSON.stringify( kit.parts.form ) === '{"n":7}', JSON.stringify( kit.parts.form ) );
    check( 'the Running app draws with the kit, with no problem reported', kit.running.initialized && kit.running.problems.length === 0,
        kit.running.initialized ? kit.running.problems.join( '; ' ) : 'never said it was initialized' );
    check( 'the Running app reads its runs through a data tool, in the frame', ( kit.running.calls ?? 0 ) >= 1, kit.running.calls ?? 0 );

    check( 'each project\'s proxy has an origin of its own', new Set( proxies.map( ( frame ) => frame.origin ) ).size === 4,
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

    // Not throttled when covered: measured 2026-12-12, a window the screen hid (the person away) had its timers held to
    // one a second, which reads as an app freezing the page when it is the system pausing a page nobody sees.
    const window = new BrowserWindow( { width: 900, height: 500, show: true,
        webPreferences: { preload: path.join( here, 'preload.cjs' ), contextIsolation: true, nodeIntegration: false, sandbox: true,
            backgroundThrottling: false } } );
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
    const kit = await loadKit( ( relative ) => readFile( path.join( realPageRoot, relative ), 'utf8' ) );
    const kitApps = { parts: composeApp( partsApp, kit ), running: composeApp( runningApp(), kit ) };

    // The Running app's data tools, answered by the page as the session would: its activities, and each run's route.
    const records = runningRecords( Date.now() );
    const kitTools = {
        list_records: answerDataTool( { name: 'Running', records }, 'list_records', { kind: 'activity', limit: 1000 }, runningTools ).result,
        read_record: Object.fromEntries( records.map( ( record ) => [ record.id, { id: record.id, content: record.content } ] ) )
    };

    contents.send( 'frame-checks.start', { ...ports, kitApps, kitTools } );

    setTimeout( async () =>
    {
        const soFar = await contents.executeJavaScript( 'window.checksSoFar()' ).catch( () => 'nothing' );

        check( 'the checks finished', false, 'timed out after 60 s with ' + soFar );
        report();
    }, 60000 );
} );
