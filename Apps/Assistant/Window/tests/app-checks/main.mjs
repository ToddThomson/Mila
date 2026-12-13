// The checks of the window's check of a new version of an app (AssistantProjectApps.md 4.6, step 4), run in Electron
// itself (npm run test:checks): real check frames under the app frame's own policy, a version that draws passing, one
// that does not parse, throws or never starts refused in words, and one that loops refused without holding the page.
// Prints one line a check and exits 1 if any fails.

import { app, BrowserWindow, ipcMain, session } from 'electron';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { registerPageSchemes, servePage, serveApps } from '../../src/page-protocol.js';
import { frameMayLoad, refuseNetwork, webRtcPolicy } from '../../src/app-frame.js';

const here = path.dirname( fileURLToPath( import.meta.url ) );
const pageRoot = path.resolve( here, '..', '..', '..', 'Ui' );
const results = [];

function check( name, passed, detail )
{
    results.push( { name, passed, detail } );
}

function report()
{
    const failed = results.filter( ( result ) => !result.passed ).length;

    for ( const result of results )
        process.stdout.write( ( result.passed ? 'PASS ' : 'FAIL ' ) + result.name + ( result.detail ? ' -- ' + result.detail : '' ) + '\n' );

    process.stdout.write( results.length + ' checks, ' + failed + ' failed\n' );
    app.exit( failed === 0 && results.length > 0 ? 0 : 1 );
}

registerPageSchemes();

app.whenReady().then( async () =>
{
    await refuseNetwork( session.defaultSession );
    servePage( pageRoot );
    serveApps( pageRoot );

    const window = new BrowserWindow( { width: 900, height: 700, show: false,
        webPreferences: { preload: path.join( here, 'preload.cjs' ), contextIsolation: true, nodeIntegration: false, sandbox: true,
            backgroundThrottling: false } } );
    const contents = window.webContents;
    const navigations = [];

    contents.on( 'will-navigate', ( event ) => event.preventDefault() );
    contents.on( 'will-frame-navigate', ( event ) =>
    {
        if ( event.isMainFrame )
            return;

        navigations.push( event.url );

        if ( !frameMayLoad( event.url ) )
            event.preventDefault();
    } );
    contents.setWindowOpenHandler( () => ( { action: 'deny' } ) );
    contents.setWebRTCIPHandlingPolicy( webRtcPolicy );

    ipcMain.once( 'app-checks.finished', ( event, outcome ) =>
    {
        const said = ( name ) => ( outcome.answers[ name ] ?? [ 'no answer' ] ).join( '; ' );
        const refusedWith = ( name, pattern ) => Array.isArray( outcome.answers[ name ] ) && outcome.answers[ name ].some( ( problem ) => pattern.test( problem ) );

        check( 'a version that draws, calling a tool it names, passes', Array.isArray( outcome.answers.draws ) && outcome.answers.draws.length === 0, said( 'draws' ) );
        check( 'a version that does not parse is refused with the parser\'s words', refusedWith( 'does-not-parse', /SyntaxError/ ), said( 'does-not-parse' ) );
        check( 'a version that throws is refused with the error', refusedWith( 'throws', /rows is not defined/ ), said( 'throws' ) );
        check( 'a version that never starts is refused, saying so', refusedWith( 'never-starts', /never started/ ), said( 'never-starts' ) );
        check( 'a version that loops is refused when its time is up', refusedWith( 'loops', /did not finish drawing/ ), said( 'loops' ) );
        check( 'the page keeps its beat while a version loops', outcome.longestGap < 250, 'longest gap ' + outcome.longestGap + ' ms' );
        check( 'no frame went anywhere but a check\'s proxy', navigations.length > 0 && navigations.every( ( url ) => frameMayLoad( url ) && url.includes( '-check/' ) ),
            navigations.join( ', ' ) );

        // Frames go once their app answers its teardown, or a second later; the looping one never answers.
        setTimeout( async () =>
        {
            const left = await contents.executeJavaScript( 'document.querySelectorAll( "iframe" ).length' );

            check( 'every check\'s frame is gone once its check is over', left === 0, left + ' left' );

            // The page tells the session its kit from this file; served as no file, the session took the window for closed
            // (Todd's first run, 2026-12-12).
            const described = await contents.executeJavaScript( 'fetch( "/app-kit/description.md" ).then( ( response ) => response.status + " " + response.headers.get( "content-type" ) )' );

            check( 'the window serves the kit\'s description to the page', described.startsWith( '200 text/markdown' ), described );
            report();
        }, 2000 );
    } );

    contents.on( 'console-message', ( event ) => process.stderr.write( 'page: ' + event.message + '\n' ) );
    await contents.loadURL( 'mila://app/tests/app-checks/page.html' );
    contents.send( 'app-checks.start' );

    setTimeout( async () =>
    {
        const soFar = await contents.executeJavaScript( 'window.appChecksSoFar?.() ?? "nothing"' ).catch( () => 'nothing' );

        check( 'the checks finished', false, 'timed out after 60 s, answered ' + soFar );
        report();
    }, 60000 );
} );
