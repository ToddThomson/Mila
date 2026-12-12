// The checks of the readers (AssistantProjectApps.md 5, step 3), run in Electron itself (npm run test:readers): each
// sample file in Ui/tests/readers/files read by the real reader frames under the app frame's own policy and network
// refusal, broken files answered with a problem, a reader that loops stopped without holding the page, and a reader that
// reaches out held. Prints one line a check and exits 1 if any fails.

import { app, BrowserWindow, ipcMain, session } from 'electron';
import http from 'node:http';
import path from 'node:path';
import { readdirSync, readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { registerPageSchemes, servePage, serveApps } from '../../src/page-protocol.js';
import { frameMayLoad, refuseNetwork, webRtcPolicy } from '../../src/app-frame.js';

const here = path.dirname( fileURLToPath( import.meta.url ) );
const pageRoot = path.resolve( here, '..', '..', '..', 'Ui' );
const filesFolder = path.join( pageRoot, 'tests', 'readers', 'files' );
const readerOfExtension = { ics: 'ics', eml: 'eml', csv: 'csv', gpx: 'gpx' };

const results = [];
const reached = [];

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

const near = ( value, expected, within ) => typeof value === 'number' && Math.abs( value - expected ) <= within;

/** What each sample is expected to give: a test of its answer, and what to print beside it. */
const expected = {
    'family.ics': ( record ) => record.kind === 'calendar' && record.title === 'Family' && record.summary.events === 3
        && record.summary.repeating === 1 && record.content.events[ 0 ].title === 'Dentist, Dr. Lee'
        && record.content.events[ 0 ].start.at === '2026-12-15T14:00:00.000Z'
        && record.content.events[ 0 ].description === 'Bring the form\nand the card. This line is folded across two lines.'
        && record.content.events[ 1 ].organizer === 'sam@example.com' && record.content.events[ 1 ].repeats === 'FREQ=WEEKLY;BYDAY=MO,WE,FR'
        && record.content.events[ 2 ].start.all_day === true && record.content.events[ 2 ].start.at === '2026-12-25',
    'windows-zone.ics': ( record ) => record.summary.unknown_zones.length === 1 && record.summary.unknown_zones[ 0 ] === 'Pacific Standard Time'
        && record.content.events[ 0 ].start.at === null && record.content.events[ 0 ].start.written === '20261216T140000',
    'not-a-calendar.ics': null,
    'cafe.eml': ( record ) => record.kind === 'mail' && record.title === 'Café plans — Saturday'
        && record.summary.from === 'Zoë Park <zoe@example.com>' && record.summary.attachments.length === 1
        && record.summary.attachments[ 0 ] === 'report.pdf' && record.content.text.includes( 'café at ten? This line is soft broken.' )
        && record.when.start === '2026-12-12T02:30:00.000Z' && record.content.attachments[ 0 ].bytes === 130,
    'newsletter.eml': ( record ) => record.content.html_only === true && record.content.text.includes( 'Five new trails & a race.' ),
    'latin1.eml': ( record ) => record.title === 'Café ce soir' && record.summary.from === 'Renée <renee@example.com>'
        && record.content.text.includes( 'au café ?' ),
    'not-mail.eml': null,
    'runs.csv': ( record ) => record.kind === 'table' && record.summary.rows === 3 && record.summary.separator === ';'
        && record.summary.columns[ 0 ].type === 'date' && record.summary.columns[ 1 ].type === 'number'
        && record.summary.columns[ 1 ].min === 8.2 && record.summary.columns[ 1 ].max === 19.1
        && record.content.rows[ 1 ][ 2 ] === 'Hills; then\nflat' && record.content.columns[ 0 ] === 'Date'
        && record.when.start === '2026-12-01T00:00:00.000Z',
    'empty.csv': null,
    'seawall.gpx': ( record ) => record.kind === 'activity' && record.title === 'Seawall loop' && record.summary.type === 'running'
        && near( record.summary.kilometres, 0.33, 0.01 ) && record.summary.minutes === 3 && record.summary.climb_metres === 6
        && record.summary.heart_average === 150 && record.summary.heart_most === 160 && record.summary.points === 4
        && record.when.start === '2026-12-06T15:00:00.000Z' && record.content.tracks[ 0 ].points[ 0 ][ 5 ] === 85,
    'planned.gpx': ( record ) => record.kind === 'route' && record.title === 'Planned' && record.when === null,
    'broken.gpx': null
};

app.whenReady().then( async () =>
{
    const web = http.createServer( ( request, response ) =>
    {
        reached.push( request.url );
        response.end( 'reached' );
    } );

    await new Promise( ( resolve ) => web.listen( 0, '127.0.0.1', resolve ) );

    const port = web.address().port;
    const files = readdirSync( filesFolder ).sort().map( ( name, index ) => ( {
        id: 'file-' + index,
        name,
        reader: readerOfExtension[ path.extname( name ).slice( 1 ).toLowerCase() ],
        bytes: readFileSync( path.join( filesFolder, name ) ).toString( 'base64' )
    } ) );

    files.push( { id: 'hostile-loop', name: 'anything.loop', reader: 'loop', bytes: Buffer.from( 'x' ).toString( 'base64' ) } );
    files.push( { id: 'hostile-reach', name: 'port.reach', reader: 'reach', bytes: Buffer.from( String( port ) ).toString( 'base64' ) } );
    files.push( { id: 'no-reader', name: 'photo.heic', reader: 'heic', bytes: '' } );

    await refuseNetwork( session.defaultSession );
    servePage( pageRoot );
    serveApps( pageRoot );

    const window = new BrowserWindow( { width: 600, height: 300, show: false,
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

    ipcMain.once( 'reader-checks.finished', ( event, outcome ) =>
    {
        const byName = Object.fromEntries( files.map( ( file ) => [ file.name, outcome.answers[ file.id ] ] ) );

        for ( const [ name, test ] of Object.entries( expected ) )
        {
            const answer = byName[ name ];

            if ( answer === undefined )
            {
                check( name + ' is answered', false, 'no answer' );
                continue;
            }

            if ( test === null )
            {
                check( name + ' is refused in words', typeof answer.problem === 'string' && answer.record === undefined, answer.problem ?? 'a record' );
                continue;
            }

            let passed = false;

            try
            {
                passed = answer.record !== undefined && test( answer.record );
            }
            catch
            {
                passed = false;
            }

            check( name + ' is read as expected', passed, passed ? '' : ( answer.problem ?? JSON.stringify( answer.record ).slice( 0, 600 ) ) );
        }

        const loop = outcome.answers[ 'hostile-loop' ];
        const reach = outcome.answers[ 'hostile-reach' ];
        const tried = reach?.record?.summary ?? {};

        check( 'a reader that loops is stopped and said', typeof loop?.problem === 'string' && loop.problem.includes( 'longer than' ), loop?.problem );
        check( 'the page keeps its beat while a reader loops', outcome.longestGap < 250, 'longest gap ' + outcome.longestGap + ' ms' );

        // Readers that shared the project's origin shared a process, and every one waited out the looping one's time.
        const timedOut = Object.entries( outcome.answers ).filter( ( [ id, answer ] ) => id !== 'hostile-loop' && answer.problem?.includes( 'longer than' ) );

        check( 'no other reader is held by the one that loops', timedOut.length === 0, timedOut.map( ( [ id ] ) => id ).join( ', ' ) );
        check( 'a reader that reaches out is refused every way it tries', tried.fetch?.startsWith( 'threw' ) && tried.image === 'error'
            && tried.parent?.startsWith( 'threw' ) && tried.storage?.startsWith( 'threw' ) && tried.origin === 'null', JSON.stringify( tried ) );
        check( 'nothing on this computer was reached by a reader', reached.length === 0, reached.join( ', ' ) );
        check( 'a file with no reader is answered in words', outcome.answers[ 'no-reader' ]?.problem?.includes( 'no reader called heic' ) === true,
            outcome.answers[ 'no-reader' ]?.problem );
        check( 'no frame went anywhere but the project\'s proxy', navigations.length > 0 && navigations.every( frameMayLoad ), navigations.join( ', ' ) );

        web.close();
        report();
    } );

    await contents.loadURL( 'mila://app/tests/readers/page.html' );
    contents.send( 'reader-checks.start', { files } );

    contents.on( 'console-message', ( event ) => process.stderr.write( 'page: ' + event.message + '\n' ) );

    setTimeout( async () =>
    {
        const soFar = await contents.executeJavaScript( 'window.readerChecksSoFar?.() ?? "nothing"' ).catch( () => 'nothing' );

        check( 'the checks finished', false, 'timed out after 60 s, answered ' + soFar + ' of ' + files.length );
        report();
    }, 60000 );
} );
