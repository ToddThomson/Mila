// A project's app (AssistantProjectApps.md 4.1, 4.4, 4.5, 8): the page as MCP Apps' host -- every message checked,
// answered or refused, nothing sent to the app before it says it is initialized, a teardown that does not wait forever
// -- the page's state of which project has an app and whether it shows, and the mock's answers.

import { test } from 'node:test';
import assert from 'node:assert/strict';

import { readMessage, createAppHost, hostContext, themeValues, themeVariables, protocolVersion, refusedCode, invalidRequestCode,
    unknownMethodCode, messageLimit, teardownMilliseconds, readModelContext, contextTextLimit } from '../app-host.js';
import { createInitialState, reduce, projectApp, shownApp, projectAppToAsk, lastAppView, appFailed, projectState, workspaceOverview } from '../state.js';
import { createAppCalls, appCallMilliseconds } from '../app-calls.js';
import { createMockSession } from '../mock/session.js';
import { seedRuns, seedRoute, runningApp, runningRecords } from '../mock/apps/running.js';
import { createClock } from './clock.js';

const now = Date.UTC( 2026, 11, 11, 15, 0, 0 );

// ---- Messages ---------------------------------------------------------------------------------

test( 'a request, a notification and a response are read as JSON-RPC 2.0', () =>
{
    assert.deepEqual( readMessage( { jsonrpc: '2.0', id: 1, method: 'ui/initialize', params: { a: 1 } } ),
        { kind: 'request', id: 1, method: 'ui/initialize', params: { a: 1 } } );
    assert.deepEqual( readMessage( { jsonrpc: '2.0', method: 'ui/notifications/initialized' } ),
        { kind: 'notification', method: 'ui/notifications/initialized', params: {} } );
    assert.deepEqual( readMessage( { jsonrpc: '2.0', id: 'x', result: {} } ), { kind: 'response', id: 'x', result: {}, error: undefined } );
} );

test( 'what is not a JSON-RPC message is named as a problem, not read', () =>
{
    const malformed = [
        null, 'text', [ 1 ], {},
        { jsonrpc: '1.0', id: 1, method: 'ping' },
        { jsonrpc: '2.0', method: 42 },
        { jsonrpc: '2.0', method: '' },
        { jsonrpc: '2.0', method: 'ping', params: 'all of it' },
        { jsonrpc: '2.0', id: { nested: true }, method: 'ping' },
        { jsonrpc: '2.0', id: 1.5, method: 'ping' },
        { jsonrpc: '2.0', id: 1 },
        { jsonrpc: '2.0', id: 1, result: {}, error: {} },
        { jsonrpc: '2.0', method: 'ping', params: { text: 'x'.repeat( messageLimit ) } }
    ];

    for ( const data of malformed )
        assert.equal( typeof readMessage( data ).problem, 'string', JSON.stringify( data )?.slice( 0, 80 ) );
} );

// ---- The host -----------------------------------------------------------------------------------

function startHost( extra )
{
    const posted = [];
    const records = [];
    const timers = [];
    const host = createAppHost( {
        html: '<p>app</p>',
        post: ( message ) => posted.push( message ),
        record: ( entry ) => records.push( entry ),
        context: () => ( { theme: 'light' } ),
        version: '0.21.0',
        schedule: ( callback, milliseconds ) => { timers.push( { callback, milliseconds } ); return timers.length; },
        cancel: ( handle ) => { timers[ handle - 1 ].cancelled = true; },
        ...extra
    } );

    return { host, posted, records, timers };
}

function initialized( started )
{
    started.host.receive( { jsonrpc: '2.0', method: 'ui/notifications/sandbox-proxy-ready', params: {} } );
    started.host.receive( { jsonrpc: '2.0', id: 1, method: 'ui/initialize', params: { protocolVersion } } );
    started.host.receive( { jsonrpc: '2.0', method: 'ui/notifications/initialized' } );

    return started;
}

test( 'the proxy is given the app once it is ready, and the app its context when it asks', () =>
{
    const { host, posted } = startHost();

    assert.equal( posted.length, 0 );
    host.receive( { jsonrpc: '2.0', method: 'ui/notifications/sandbox-proxy-ready', params: {} } );
    assert.deepEqual( posted[ 0 ], { jsonrpc: '2.0', method: 'ui/notifications/sandbox-resource-ready', params: { html: '<p>app</p>' } } );

    host.receive( { jsonrpc: '2.0', id: 7, method: 'ui/initialize', params: {} } );
    assert.equal( posted[ 1 ].id, 7 );
    assert.equal( posted[ 1 ].result.protocolVersion, protocolVersion );
    assert.deepEqual( posted[ 1 ].result.hostInfo, { name: 'Mila Assistant', version: '0.21.0' } );
    assert.deepEqual( posted[ 1 ].result.hostContext, { theme: 'light' } );
    assert.equal( host.phase(), 'initializing' );

    host.receive( { jsonrpc: '2.0', method: 'ui/notifications/initialized' } );
    assert.equal( host.phase(), 'running' );
} );

test( 'a second proxy-ready does not load the app again, and a second initialize is refused', () =>
{
    const started = initialized( startHost() );
    const before = started.posted.length;

    started.host.receive( { jsonrpc: '2.0', method: 'ui/notifications/sandbox-proxy-ready', params: {} } );
    assert.equal( started.posted.length, before );

    started.host.receive( { jsonrpc: '2.0', id: 2, method: 'ui/initialize', params: {} } );
    assert.equal( started.posted.at( -1 ).error.code, invalidRequestCode );
} );

test( 'nothing of the page\'s own reaches an app before it says it is initialized', () =>
{
    const { host, posted } = startHost();

    host.contextChanged( { theme: 'dark' } );
    host.receive( { jsonrpc: '2.0', method: 'ui/notifications/sandbox-proxy-ready', params: {} } );
    host.receive( { jsonrpc: '2.0', id: 1, method: 'ui/initialize', params: {} } );
    host.contextChanged( { theme: 'dark' } );
    assert.equal( posted.filter( ( message ) => message.method === 'ui/notifications/host-context-changed' ).length, 0 );

    host.receive( { jsonrpc: '2.0', method: 'ui/notifications/initialized' } );
    host.contextChanged( { theme: 'dark' } );
    assert.deepEqual( posted.at( -1 ), { jsonrpc: '2.0', method: 'ui/notifications/host-context-changed', params: { theme: 'dark' } } );
} );

test( 'what the page does not offer an app yet is refused in words, and an unknown method as unknown', () =>
{
    const started = initialized( startHost() );

    for ( const method of [ 'tools/call', 'resources/read', 'ui/message', 'ui/open-link' ] )
    {
        started.host.receive( { jsonrpc: '2.0', id: method, method, params: {} } );
        assert.equal( started.posted.at( -1 ).id, method );
        assert.equal( started.posted.at( -1 ).error.code, refusedCode, method );
        assert.ok( started.records.some( ( entry ) => entry.method === method && entry.direction === 'out' && typeof entry.problem === 'string' ) );
    }

    started.host.receive( { jsonrpc: '2.0', id: 'what', method: 'window/close', params: {} } );
    assert.equal( started.posted.at( -1 ).error.code, unknownMethodCode );

    started.host.receive( { jsonrpc: '2.0', id: 'p', method: 'ping' } );
    assert.deepEqual( started.posted.at( -1 ), { jsonrpc: '2.0', id: 'p', result: {} } );
} );

test( 'a tool call is answered from the session once the app is answered its hello, and a refusal is a result marked an error', async () =>
{
    const asked = [];
    const answers = { list_records: { result: { records: [ { id: 'a' } ], more: 0 } }, read_record: { problem: 'There is no record b.' } };
    const started = startHost( { onToolCall: ( tool, args ) => { asked.push( [ tool, args ] ); return Promise.resolve( answers[ tool ] ); } } );
    const settle = () => new Promise( ( resolve ) => setImmediate( resolve ) );

    started.host.receive( { jsonrpc: '2.0', id: 'early', method: 'tools/call', params: { name: 'list_records', arguments: {} } } );
    assert.equal( started.posted.at( -1 ).error.code, invalidRequestCode, 'not before ui/initialize is answered' );

    started.host.receive( { jsonrpc: '2.0', method: 'ui/notifications/sandbox-proxy-ready', params: {} } );
    started.host.receive( { jsonrpc: '2.0', id: 1, method: 'ui/initialize', params: { protocolVersion } } );
    started.host.receive( { jsonrpc: '2.0', id: 'l', method: 'tools/call', params: { name: 'list_records', arguments: { kind: 'activity' } } } );
    await settle();

    assert.deepEqual( asked, [ [ 'list_records', { kind: 'activity' } ] ] );
    assert.deepEqual( started.posted.at( -1 ), { jsonrpc: '2.0', id: 'l', result: { content: [ { type: 'text', text: '{"records":[{"id":"a"}],"more":0}' } ],
        structuredContent: { records: [ { id: 'a' } ], more: 0 } } } );

    started.host.receive( { jsonrpc: '2.0', id: 'r', method: 'tools/call', params: { name: 'read_record', arguments: { id: 'b' } } } );
    await settle();
    assert.deepEqual( started.posted.at( -1 ), { jsonrpc: '2.0', id: 'r', result: { content: [ { type: 'text', text: 'There is no record b.' } ], isError: true } } );
    assert.ok( started.records.some( ( entry ) => entry.method === 'tools/call' && entry.problem === 'There is no record b.' ) );

    for ( const params of [ {}, { name: '' }, { name: 'x'.repeat( 201 ) }, { name: 'list_records', arguments: [ 1 ] }, { name: 'list_records', arguments: 'all' } ] )
    {
        started.host.receive( { jsonrpc: '2.0', id: 'bad', method: 'tools/call', params } );
        assert.equal( started.posted.at( -1 ).error.code, invalidRequestCode, JSON.stringify( params ) );
    }

    assert.equal( asked.length, 2, 'nothing malformed reaches the session' );
} );

test( 'an answer that arrives after the app has gone is not sent to it', async () =>
{
    let answer = null;
    const started = initialized( startHost( { onToolCall: () => new Promise( ( resolve ) => { answer = resolve; } ) } ) );

    started.host.receive( { jsonrpc: '2.0', id: 'slow', method: 'tools/call', params: { name: 'list_records', arguments: {} } } );
    started.host.teardown( 'The app changed.' );

    const before = started.posted.length;

    answer( { result: {} } );
    await new Promise( ( resolve ) => setImmediate( resolve ) );
    assert.equal( started.posted.length, before );
} );

test( 'the page relays an app\'s call to the session and gives back its answer, or says when none came', async () =>
{
    const sent = [];
    const timers = [];
    const calls = createAppCalls( { send: ( message ) => sent.push( message ),
        schedule: ( callback, milliseconds ) => { timers.push( { callback, milliseconds } ); return timers.length; },
        cancel: ( handle ) => { timers[ handle - 1 ].cancelled = true; } } );

    const first = calls.call( 'project-a', 'list_records', { kind: 'activity' } );

    assert.deepEqual( sent[ 0 ], { type: 'app.call', id: 'call-1', project: 'project-a', tool: 'list_records', arguments: { kind: 'activity' } } );
    assert.equal( calls.received( { type: 'app.result', id: 'call-1', result: { records: [] } } ), true );
    assert.deepEqual( await first, { result: { records: [] } } );
    assert.ok( timers[ 0 ].cancelled );
    assert.equal( calls.received( { type: 'app.result', id: 'call-1', result: {} } ), false, 'answered once' );

    const second = calls.call( 'project-a', 'read_record', { id: 'b' } );

    calls.received( { type: 'app.result', id: 'call-2', problem: 'There is no record b.' } );
    assert.deepEqual( await second, { problem: 'There is no record b.' } );

    const third = calls.call( 'project-a', 'list_records', {} );

    assert.equal( timers[ 2 ].milliseconds, appCallMilliseconds );
    timers[ 2 ].callback();
    assert.deepEqual( await third, { problem: 'Mila did not answer in time.' } );
} );

test( 'a malformed message is recorded with its problem, and a malformed request with an id is answered', () =>
{
    const started = initialized( startHost() );
    const before = started.posted.length;

    started.host.receive( 'not even an object' );
    assert.equal( started.posted.length, before );
    assert.equal( started.records.at( -1 ).direction, 'in' );
    assert.equal( typeof started.records.at( -1 ).problem, 'string' );

    started.host.receive( { jsonrpc: '2.0', id: 9, method: 'ping', params: 'everything' } );
    assert.equal( started.posted.at( -1 ).id, 9 );
    assert.equal( started.posted.at( -1 ).error.code, invalidRequestCode );
} );

test( 'the app\'s size is read from its size-changed notice', () =>
{
    const started = initialized( startHost() );

    started.host.receive( { jsonrpc: '2.0', method: 'ui/notifications/size-changed', params: { width: 640, height: 900 } } );
    assert.deepEqual( started.host.size(), { width: 640, height: 900 } );

    started.host.receive( { jsonrpc: '2.0', method: 'ui/notifications/size-changed', params: { width: 'wide', height: 1 } } );
    assert.deepEqual( started.host.size(), { width: 640, height: 900 } );
} );

test( 'a teardown waits for the app\'s answer, and goes without one when it does not come', async () =>
{
    const answered = initialized( startHost() );
    const waiting = answered.host.teardown( 'The project was closed.' );
    const request = answered.posted.at( -1 );

    assert.equal( request.method, 'ui/resource-teardown' );
    assert.deepEqual( request.params, { reason: 'The project was closed.' } );
    answered.host.receive( { jsonrpc: '2.0', id: request.id, result: {} } );
    assert.equal( await waiting, true );
    assert.equal( answered.timers[ 0 ].cancelled, true );

    const silent = initialized( startHost() );
    const silentWaiting = silent.host.teardown( 'gone' );

    assert.equal( silent.timers[ 0 ].milliseconds, teardownMilliseconds );
    silent.timers[ 0 ].callback();
    assert.equal( await silentWaiting, false );

    // Once going, the app's requests are not answered.
    const before = silent.posted.length;

    silent.host.receive( { jsonrpc: '2.0', id: 5, method: 'ping' } );
    assert.equal( silent.posted.length, before );
} );

test( 'an app that never started is torn down at once, with nothing sent', async () =>
{
    const { host, posted } = startHost();

    assert.equal( await host.teardown( 'gone' ), false );
    assert.equal( posted.length, 0 );
} );

test( 'the host context gives the theme, its variables, the frame\'s size and where the person is', () =>
{
    const page = { '--surface': '#ffffff', '--fg': ' #17171a ', '--sans': 'system-ui' };
    const variables = themeValues( ( name ) => page[ name ] ?? '' );

    assert.deepEqual( variables, { '--color-background-primary': '#ffffff', '--color-text-primary': '#17171a', '--color-background-inverse': '#17171a',
        '--font-sans': 'system-ui' } );

    for ( const name of Object.keys( themeVariables ) )
        assert.match( name, /^--(color-(background|text|border|ring)|font)-/ );

    const context = hostContext( { theme: 'dark', variables, width: 800, height: 600, locale: 'en-CA', timeZone: 'America/Vancouver' } );

    assert.equal( context.theme, 'dark' );
    assert.deepEqual( context.styles, { variables } );
    assert.equal( context.displayMode, 'inline' );
    assert.deepEqual( context.availableDisplayModes, [ 'inline' ] );
    assert.deepEqual( context.containerDimensions, { width: 800, height: 600 } );
    assert.equal( context.platform, 'desktop' );
} );

// ---- The page's state -----------------------------------------------------------------------------

function project( id, name )
{
    return { v: 1, id, name, purpose: '', instructions: '', root: null, created: '2026-12-01T00:00:00Z', updated: '2026-12-01T00:00:00Z' };
}

function inProject( id )
{
    let state = createInitialState();

    state = reduce( state, { type: 'projects.list', items: [ project( 'project-a', 'A' ), project( 'project-b', 'B' ) ] } );
    state = reduce( state, { type: 'place.open', place: 'project', project: id } );

    return state;
}

// Todd, 2026-12-16: an app that couldn't open waits on the person, said once wherever the project is, until a new
// version loads.
test( 'an app that could not be drawn waits on the person until a new version of it loads', () =>
{
    let state = createInitialState();

    state = reduce( state, { type: 'projects.list', items: [ { ...project( 'project-a', 'Ants' ), app: 'Ant Explorer' }, project( 'project-b', 'B' ) ] } );
    assert.equal( appFailed( state, 'project-a' ), false );
    assert.equal( projectState( state, 'project-a' ), 'quiet' );

    state = reduce( state, { type: 'app.failed', project: 'project-a' } );
    assert.equal( appFailed( state, 'project-a' ), true );
    assert.equal( projectState( state, 'project-a' ), 'waiting' );
    assert.deepEqual( workspaceOverview( state ).brokenApps.map( ( held ) => held.app ), [ 'Ant Explorer' ] );

    state = reduce( state, { type: 'app.loaded', project: 'project-a', app: { name: 'Ant Explorer', html: '<p>fixed</p>', kit: 1 } } );
    assert.equal( appFailed( state, 'project-a' ), false );
    assert.deepEqual( workspaceOverview( state ).brokenApps, [] );
} );

test( 'an open project\'s app is asked for once, and a project with none shows its page', () =>
{
    let state = inProject( 'project-a' );

    assert.equal( projectAppToAsk( state ), 'project-a' );
    state = reduce( state, { type: 'app.open', project: 'project-a' } );
    assert.equal( projectAppToAsk( state ), null );
    assert.equal( projectApp( state ), null );

    state = reduce( state, { type: 'app.loaded', project: 'project-a', app: null } );
    assert.equal( projectAppToAsk( state ), null );
    assert.equal( shownApp( state ), null );
} );

test( 'a project with an app opens on it, its page shows on asking, and it opens on its app again when opened anew', () =>
{
    let state = inProject( 'project-a' );

    state = reduce( state, { type: 'app.loaded', project: 'project-a', app: { name: 'Running', html: '<p>runs</p>' } } );
    assert.deepEqual( shownApp( state ), { name: 'Running', html: '<p>runs</p>', kit: null } );

    state = reduce( state, { type: 'app.hide' } );
    assert.equal( shownApp( state ), null );
    assert.notEqual( projectApp( state ), null );

    state = reduce( state, { type: 'place.open', place: 'project', project: 'project-a' } );
    assert.equal( shownApp( state ), null );

    state = reduce( state, { type: 'place.open', place: 'project', project: 'project-b' } );
    state = reduce( state, { type: 'place.open', place: 'project', project: 'project-a' } );
    assert.notEqual( shownApp( state ), null );

    state = reduce( state, { type: 'place.open', place: 'workspace' } );
    assert.equal( shownApp( state ), null );
} );

test( 'what the session gives that is not an app is no app', () =>
{
    let state = inProject( 'project-a' );

    for ( const app of [ 'text', { name: 'x' }, { html: 42 }, [] ] )
    {
        state = reduce( state, { type: 'app.loaded', project: 'project-a', app } );
        assert.equal( projectApp( state ), null, JSON.stringify( app ) );
    }

    state = reduce( state, { type: 'app.loaded', project: 'project-a', app: { html: '<p></p>' } } );
    assert.equal( projectApp( state ).name, 'App' );
} );

// ---- The mock ------------------------------------------------------------------------------------

function mockSession( scenario )
{
    const clock = createClock( now );
    const events = [];
    const session = createMockSession( { scenario, emit: ( message ) => events.push( message ), schedule: clock.schedule, cancel: clock.cancel, now: clock.now } );

    session.handle( { v: 1, type: 'ready' } );

    return { events, session };
}

test( 'scenario 23 adds Running, whose app the mock gives, and no app for the others', () =>
{
    const { events, session } = mockSession( 23 );
    const listed = events.filter( ( event ) => event.type === 'projects.list' ).at( -1 );

    assert.ok( listed.items.some( ( item ) => item.id === 'project-mock-running' && item.name === 'Running' ) );

    session.handle( { v: 1, type: 'app.open', project: 'project-mock-running' } );
    const running = events.at( -1 );

    assert.equal( running.type, 'app.loaded' );
    assert.equal( running.project, 'project-mock-running' );
    assert.equal( running.app.name, 'Running' );
    assert.match( running.app.html, /^<!doctype html>/ );
    assert.match( running.app.html, /kit\.start\(/ );
    assert.equal( running.app.kit, 1 );

    session.handle( { v: 1, type: 'app.open', project: 'project-mock-kyoto' } );
    assert.deepEqual( events.at( -1 ), { v: 1, type: 'app.loaded', project: 'project-mock-kyoto', app: null } );
} );

test( 'without scenario 23 there is no Running and no app', () =>
{
    const { events, session } = mockSession( 16 );
    const listed = events.filter( ( event ) => event.type === 'projects.list' ).at( -1 );

    assert.ok( !listed.items.some( ( item ) => item.id === 'project-mock-running' ) );
    session.handle( { v: 1, type: 'app.open', project: 'project-mock-calculator' } );
    assert.equal( events.at( -1 ).app, null );
} );

test( 'the example app\'s runs are five weeks to yesterday, and its records are as the gpx reader makes them', () =>
{
    const runs = seedRuns( now );
    const first = new Date( runs[ 0 ].date ).getTime();
    const last = new Date( runs.at( -1 ).date ).getTime();
    const records = runningRecords( now );

    assert.ok( runs.length >= 15 );
    assert.ok( now - first <= 36 * 24 * 60 * 60 * 1000 );
    assert.ok( last < now );
    assert.ok( runs.every( ( run ) => run.kilometres > 0 && run.minutes > 0 && run.heart > 100 ) );
    assert.equal( records.length, runs.length );
    assert.ok( records.every( ( record ) => /^[0-9a-f]{32}$/.test( record.id ) && record.kind === 'activity' && record.content.tracks[ 0 ].points.length > 100 ) );
    assert.equal( new Set( records.map( ( record ) => record.id ) ).size, records.length );
    assert.doesNotMatch( runningApp(), /id="data"/, 'the app carries no data of its own' );
} );

test( 'scenario 23\'s Running app is answered the data tools its app.json names, and refused the rest', () =>
{
    const { events, session } = mockSession( 23 );
    const ask = ( tool, args ) =>
    {
        session.handle( { v: 1, type: 'app.call', id: 'c-' + tool, project: 'project-mock-running', tool, arguments: args } );

        return events.at( -1 );
    };

    const listed = ask( 'list_records', { kind: 'activity', limit: 3 } );

    assert.equal( listed.type, 'app.result' );
    assert.equal( listed.id, 'c-list_records' );
    assert.equal( listed.result.records.length, 3 );
    assert.ok( listed.result.records[ 0 ].when.start > listed.result.records[ 1 ].when.start, 'newest first' );
    assert.ok( listed.result.more > 0 );

    const read = ask( 'read_record', { id: listed.result.records[ 0 ].id } );

    assert.ok( read.result.content.tracks[ 0 ].points.length > 100 );
    assert.match( ask( 'search_records', { words: 'long' } ).problem, /does not name search_records/ );
    assert.match( ask( 'run_command', {} ).problem, /not a tool Mila offers an app/ );
} );

test( 'the longest run\'s route is a loop of about its length, the same for one length', () =>
{
    const route = seedRoute( 19 );
    const radians = ( degrees ) => degrees * Math.PI / 180;
    let metres = 0;

    for ( let index = 1; index < route.length; index = index + 1 )
    {
        const [ lat1, lon1 ] = route[ index - 1 ];
        const [ lat2, lon2 ] = route[ index ];
        const a = Math.sin( radians( lat2 - lat1 ) / 2 ) ** 2 + Math.cos( radians( lat1 ) ) * Math.cos( radians( lat2 ) ) * Math.sin( radians( lon2 - lon1 ) / 2 ) ** 2;

        metres = metres + 2 * 6371000 * Math.asin( Math.sqrt( a ) );
    }

    assert.deepEqual( route[ 0 ], route.at( -1 ) );
    assert.ok( metres > 14000 && metres < 26000, 'about 19 km: ' + Math.round( metres ) + ' m' );
    assert.deepEqual( seedRoute( 19 ), route );
} );

test( 'what an app tells Mila the person sees is taken, each replacing the last, and refused when malformed or too long', () =>
{
    assert.deepEqual( readModelContext( { content: [ { type: 'text', text: 'On Runs' } ], structuredContent: { page: 'runs' } } ),
        { text: 'On Runs', structured: { page: 'runs' } } );
    assert.equal( readModelContext( { content: [ { type: 'image', data: 'x' } ] } ).problem, 'Invalid content format' );
    assert.equal( readModelContext( { content: 'On Runs' } ).problem, 'Invalid content format' );
    assert.equal( readModelContext( { structuredContent: [ 1 ] } ).problem, 'Invalid content format' );
    assert.match( readModelContext( { content: [ { type: 'text', text: 'x'.repeat( contextTextLimit + 1 ) } ] } ).problem, /denied/ );
} );

test( 'the host answers an app\'s context, hands it on, and shows a page only to an app that is running', () =>
{
    const given = [];
    const posted = [];
    let running = 0;
    const host = createAppHost( { html: '<p></p>', post: ( message ) => posted.push( message ), record() {}, context: () => ( {} ),
        onModelContext: ( told ) => given.push( told ), onRunning: () => { running = running + 1; } } );

    host.show( { page: 'runs' } );
    assert.ok( !posted.some( ( message ) => message.method === 'ui/notifications/tool-input' ), 'not before the app is running' );

    host.receive( { jsonrpc: '2.0', method: 'ui/notifications/sandbox-proxy-ready', params: {} } );
    host.receive( { jsonrpc: '2.0', id: 1, method: 'ui/initialize', params: {} } );
    host.receive( { jsonrpc: '2.0', method: 'ui/notifications/initialized', params: {} } );
    assert.equal( running, 1 );

    host.receive( { jsonrpc: '2.0', id: 2, method: 'ui/update-model-context', params: { content: [ { type: 'text', text: 'On Runs' } ], structuredContent: { page: 'runs' } } } );
    assert.deepEqual( posted.at( -1 ), { jsonrpc: '2.0', id: 2, result: {} } );
    assert.deepEqual( given, [ { text: 'On Runs', structured: { page: 'runs' } } ] );

    host.receive( { jsonrpc: '2.0', id: 3, method: 'ui/update-model-context', params: { content: 'bad' } } );
    assert.equal( posted.at( -1 ).error.code, refusedCode );
    assert.equal( given.length, 1 );

    host.show( { page: 'run', params: { date: 'x' } } );
    assert.deepEqual( posted.at( -1 ), { jsonrpc: '2.0', method: 'ui/notifications/tool-input', params: { arguments: { page: 'run', params: { date: 'x' } } } } );
} );

test( 'the window keeps each project\'s last view, for the app to open on and Mila to know', () =>
{
    let state = createInitialState();

    assert.equal( lastAppView( state, 'project-a' ), null );
    state = reduce( state, { type: 'app.viewed', project: 'project-a', text: 'On Runs', structured: { page: 'runs' } } );
    state = reduce( state, { type: 'app.viewed', project: 'project-b', text: 'On Overview', structured: { page: 'overview' } } );
    state = reduce( state, { type: 'app.viewed', project: 'project-a', text: 'On a run', structured: { page: 'run', params: { date: 'd' } } } );

    assert.deepEqual( lastAppView( state, 'project-a' ), { text: 'On a run', structured: { page: 'run', params: { date: 'd' } } } );
    assert.equal( lastAppView( state, 'project-b' ).text, 'On Overview' );
    assert.equal( reduce( state, { type: 'app.viewed', text: 'no project' } ), state );
} );
