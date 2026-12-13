// The window's check of a new version of a project's app before it replaces the one shown (AssistantProjectApps.md 4.6,
// step 4): the session sends `app.check` `{id, project, app: {name, html, kit}, tools}`; the page loads the version in a
// frame of its own, out of sight, on an origin of its own, answers it as the shown app is answered -- its data tools
// over the project's records, only those its app.json would name -- and sends back `app.checked` `{id, problems}`,
// each problem in words for the model, none for a version that loaded.

import { createAppHost } from './app-host.js';
import { composeApp } from './app-kit/compose.js';

// How long an app has to say it is initialized, its first page drawn; and how long after that a late error still counts.
export const checkLoadMilliseconds = 10000;
export const checkSettleMilliseconds = 1500;

// The most problems told back: the first few are what the model can act on.
export const mostProblems = 10;

// How long the shape of one data call's result may be, as told back: within the session's 500 characters a problem.
export const longestShape = 400;

/**
 * The shape of @p value, as the app's code would read it: an object's fields, a list's first item, a value's type. In
 * Todd's first run (2026-12-12) the model read `records[0].content` from list_records, which gives no content, and the
 * error alone (`reading 'rows'`) never told it so.
 */
export function shapeOf( value, depth = 0 )
{
    if ( Array.isArray( value ) )
        return value.length === 0 ? '[]' : depth >= 3 ? '[ ... ]' : '[ ' + shapeOf( value[ 0 ], depth + 1 ) + ', ... ]';

    if ( value !== null && typeof value === 'object' )
    {
        if ( depth >= 3 )
            return '{ ... }';

        const fields = Object.keys( value ).map( ( key ) =>
        {
            const inner = value[ key ];

            return inner !== null && typeof inner === 'object' ? key + ': ' + shapeOf( inner, depth + 1 ) : key;
        } );

        return '{ ' + fields.join( ', ' ) + ' }';
    }

    return value === null ? 'null' : typeof value;
}

// A parser's message the model met again and again, with the fix in words: Gemma 4 26B-A4B wrote `.map( [ a, b ] => ...)`
// in most of its first runs' apps, and the parser's words alone did not lead it to the parentheses (2026-12-12).
const fixes = [
    { message: /Malformed arrow function parameter list/, fix: 'a destructured parameter needs parentheses: write ( [ key, value ] ) => ..., not [ key, value ] => ...' }
];

/** @p text, a problem, with the fix for a mistake models are known to make, when it is one. */
export function withFix( text )
{
    const known = fixes.find( ( each ) => each.message.test( text ) );

    return known === undefined ? text : text + ' -- ' + known.fix;
}

// The size the checked version is drawn at, as a pane of the window would give it.
export const checkWidth = 800;
export const checkHeight = 600;

/**
 * One check's logic over a host (app-host.js), with no DOM: @p html is the composed document, @p post sends to the
 * check's frame, @p call relays a data tool's call (`call( tool, args )`, resolving `{result}` or `{problem}`), @p done
 * is given the problems once the check is over, and @p gone once the frame may be removed. Returns `{ receive }`.
 */
export function createAppCheck( { request, html, post, call, done, gone = () => {}, context, version = '', schedule = setTimeout, cancel = clearTimeout } )
{
    const problems = [];
    let finished = false;
    let settle = null;

    function say( text )
    {
        if ( problems.length < mostProblems && !problems.includes( text ) )
            problems.push( text );
    }

    function record( entry )
    {
        if ( entry.said !== undefined && entry.level === 'error' )
            say( withFix( entry.said ) );
        else if ( entry.problem !== undefined && entry.method === 'tools/call' )
            say( 'A data tool\'s call was refused: ' + entry.problem );
        else if ( entry.problem !== undefined && entry.direction === 'in' )
            say( 'The app sent the window a message it refused: ' + entry.problem );
    }

    // What each data call the app made gave back, by its shape, told with the problems so the model sees what its code read.
    const answered = [];

    function onToolCall( tool, args )
    {
        if ( !request.tools.includes( tool ) )
            return Promise.resolve( { problem: 'The app calls ' + tool + ', which its tools do not name.' } );

        return Promise.resolve( call( tool, args ) ).then( ( outcome ) =>
        {
            if ( outcome?.result !== undefined && answered.length < mostProblems )
            {
                const shape = shapeOf( outcome.result );

                answered.push( 'kit.call( \'' + tool + '\' ) gave ' + ( shape.length > longestShape ? shape.slice( 0, longestShape ) + ' ...' : shape ) );
            }

            return outcome;
        } );
    }

    let host = null;

    function finish()
    {
        if ( finished )
            return;

        finished = true;
        cancel( load );

        if ( settle !== null )
            cancel( settle );

        host.teardown( 'The check is over.' ).then( gone );

        // Beside what went wrong, what the app's data calls gave it: a record's content comes from read_record alone.
        const told = problems.length === 0 ? problems : [ ...problems, ...answered.map( ( line ) => 'For reference, ' + line + '.' ) ];

        done( told );
    }

    const load = schedule( () =>
    {
        const phase = host.phase();

        if ( phase === 'waiting' )
            say( 'The window could not load the app\'s frame.' );
        else if ( phase === 'loaded' )
            say( 'The app never started: its script did not call kit.start, or failed before it did.' );
        else
            say( 'The app did not finish drawing its first page within ' + checkLoadMilliseconds / 1000 + ' seconds.' );

        finish();
    }, checkLoadMilliseconds );

    // Every tab is drawn before a version passes, each given the settle time the first page had: the person may open any
    // of them, and a check of the first alone passed a version whose Transactions tab could not be drawn (Claude's
    // first-run drive, 2026-12-12). An item's page is not, since it needs a row's params.
    let tabs = [];
    const drawn = new Set();

    function onModelContext( told )
    {
        const structured = told.structured;

        if ( Array.isArray( structured?.tabs ) )
            tabs = structured.tabs.filter( ( tab ) => typeof tab === 'string' );

        if ( typeof structured?.page === 'string' )
            drawn.add( structured.page );
    }

    function nextTab()
    {
        const tab = tabs.find( ( each ) => !drawn.has( each ) );

        if ( tab === undefined )
        {
            finish();

            return;
        }

        drawn.add( tab );
        host.show( { page: tab, params: {} } );
        settle = schedule( nextTab, checkSettleMilliseconds );
    }

    host = createAppHost( { html, post, record, context, version, schedule, cancel, onToolCall, onModelContext,
        onRunning: () =>
        {
            cancel( load );
            settle = schedule( nextTab, checkSettleMilliseconds );
        } } );

    return { receive: ( data ) => host.receive( data ), finished: () => finished };
}

/**
 * The page's checks: each in a frame kept in @p holder, which must be laid out but out of sight, since an app draws at
 * the width it is given. @p send gives the session a message; @p appCalls relays data tools' calls (app-calls.js);
 * @p kit resolves with the kit's files (compose.js); @p context gives the host context at a width and height;
 * @p version is Mila Assistant's, or a function giving it.
 */
export function createAppChecks( { holder, send, appCalls, kit, context, version = '' } )
{
    const live = new Map();

    function onMessage( event )
    {
        const entry = live.get( event.origin );

        if ( entry === undefined || event.source !== entry.frame.contentWindow )
            return;

        entry.check.receive( event.data );
    }

    window.addEventListener( 'message', onMessage );

    async function check( request )
    {
        const answer = ( problems ) => send( { type: 'app.checked', id: request.id, problems } );
        const app = request.app ?? {};
        const tools = Array.isArray( request.tools ) ? request.tools.filter( ( tool ) => typeof tool === 'string' ) : [];
        let html = '';

        try
        {
            html = app.kit === null || app.kit === undefined ? String( app.html ) : composeApp( String( app.html ), await kit() );
        }
        catch ( error )
        {
            answer( [ 'The window could not put the kit into the app: ' + error.message ] );

            return;
        }

        // An origin of its own, so the version checked shares no process with the app shown, should it loop.
        const origin = 'mila-app://' + request.project + '-check';
        const frame = document.createElement( 'iframe' );

        live.get( origin )?.frame.remove();
        frame.setAttribute( 'sandbox', 'allow-scripts allow-same-origin' );
        frame.title = 'A new version of an app, being checked';
        frame.width = String( checkWidth );
        frame.height = String( checkHeight );

        const entry = { frame, check: null };

        entry.check = createAppCheck( { request: { ...request, tools }, html, version: typeof version === 'function' ? version() : version,
            post: ( message ) => frame.contentWindow?.postMessage( message, origin ),
            call: ( tool, args ) => appCalls.call( request.project, tool, args, tools ),
            context: () => context( checkWidth, checkHeight ),
            done: ( problems ) =>
            {
                if ( live.get( origin ) === entry )
                    live.delete( origin );

                answer( problems );
            },
            gone: () => frame.remove() } );

        live.set( origin, entry );
        frame.src = origin + '/proxy.html';
        holder.append( frame );
    }

    return { check };
}
