// The kit for a project's app (AssistantProjectApps.md 4.3, 12 step 2): its own script run in Node over a stand-in
// for the DOM -- every part drawing what it is given, refusing a wrong use in words naming the part, MCP Apps'
// conversation done for the app -- its place in the app's document, its description for the model, and the Running
// app drawn with it end to end.

import { test } from 'node:test';
import assert from 'node:assert/strict';
import vm from 'node:vm';
import { readFileSync } from 'node:fs';

import { composeApp, kitServes, kitVersion, loadKit } from '../app-kit/compose.js';
import { createAppHost, saidLimit } from '../app-host.js';
import { createInitialState, reduce, projectApp } from '../state.js';
import { runningApp, seedRuns } from '../mock/apps/running.js';
import { createFakeDocument } from './fake-document.js';

const kitScript = readFileSync( new URL( '../app-kit/kit.js', import.meta.url ), 'utf8' );
const kitStyle = readFileSync( new URL( '../app-kit/kit.css', import.meta.url ), 'utf8' );
const description = readFileSync( new URL( '../app-kit/description.md', import.meta.url ), 'utf8' );
const now = Date.UTC( 2026, 11, 11, 15, 0, 0 );

/** The kit in a context of its own, as an app's frame has it; @p extra adds what the frame would also have. */
function runKit( extra = {} )
{
    const document = createFakeDocument();
    const context = vm.createContext( { document, ...extra } );

    vm.runInContext( kitScript, context );

    return { kit: context.kit, document, context };
}

const wrongUse = ( part ) => ( { name: 'KitError', message: new RegExp( '^kit\\.' + part.replace( '.', '\\.' ) + ': ' ) } );

// ---- Its place in the app ---------------------------------------------------------------------

test( 'the kit leaves one global, frozen, and draws nothing until a part is called', () =>
{
    const { kit, document, context } = runKit();

    assert.deepEqual( Object.keys( context ).sort(), [ 'document', 'kit' ] );
    assert.ok( Object.isFrozen( kit ) );
    assert.equal( kit.version, kitVersion );
    assert.equal( document.body.children.length, 0 );
} );

test( 'the kit goes first in the app\'s head, before any script of the app\'s', () =>
{
    const kit = { script: 'globalThis.kit = 1;', style: 'body{}' };
    const composed = composeApp( '<!doctype html><html><head><title>A</title><script>app()</script></head><body></body></html>', kit );

    assert.ok( composed.startsWith( '<!doctype html><html><head><style data-kit="1">body{}</style><script data-kit="1">globalThis.kit = 1;</script><title>A</title>' ) );
    assert.ok( composed.indexOf( 'globalThis.kit' ) < composed.indexOf( 'app()' ) );
    assert.ok( composeApp( '<html lang="en"><body></body></html>', kit ).startsWith( '<html lang="en"><head><style' ) );
    assert.ok( composeApp( '<!doctype html><p>x</p>', kit ).startsWith( '<!doctype html><style' ) );
    assert.ok( composeApp( '<p>x</p>', kit ).startsWith( '<style' ) );
    assert.ok( composeApp( '<html><header>x</header></html>', kit ).startsWith( '<html><head><style' ), 'a header is not the head' );
} );

test( 'the kit\'s own files never close the element they are written into', () =>
{
    assert.doesNotThrow( () => composeApp( '<p></p>', { script: kitScript, style: kitStyle } ) );
    assert.throws( () => composeApp( '<p></p>', { script: 'x = "</script>"', style: '' } ) );
    assert.throws( () => composeApp( '<p></p>', { script: '', style: '</STYLE>' } ) );
} );

test( 'the page reads the kit\'s two files, and shows no app written for a newer kit', async () =>
{
    const read = [];
    const files = await loadKit( async ( path ) =>
    {
        read.push( path );

        return 'text of ' + path;
    } );

    assert.deepEqual( read, [ 'app-kit/kit.js', 'app-kit/kit.css' ] );
    assert.equal( files.script, 'text of app-kit/kit.js' );
    assert.ok( kitServes( 1 ) );
    assert.ok( !kitServes( kitVersion + 1 ) );
    assert.ok( !kitServes( 0 ) );
    assert.ok( !kitServes( '1' ) );
} );

test( 'the description for the model names every part the kit has, and nothing it lacks', () =>
{
    const { kit } = runKit();
    const parts = Object.keys( kit ).filter( ( name ) => typeof kit[ name ] === 'function' && name !== 'KitError' );
    const named = new Set( [ ...description.matchAll( /`kit\.([a-zA-Z]+)\(/g ) ].map( ( match ) => match[ 1 ] ) );
    const formats = new Set( [ ...description.matchAll( /`kit\.format\.([a-zA-Z]+)\(/g ) ].map( ( match ) => match[ 1 ] ) );

    for ( const part of parts )
        assert.ok( named.has( part ), part + ' is not described' );

    for ( const name of named )
        assert.ok( parts.includes( name ), name + ' is described but the kit has no such part' );

    assert.deepEqual( [ ...formats ].sort(), Object.keys( kit.format ).sort() );
    assert.ok( description.startsWith( '# The kit, version ' + kitVersion + '\n' ) );
} );

// ---- Formats ----------------------------------------------------------------------------------

test( 'numbers, durations and clock times read as a person writes them', () =>
{
    const { kit } = runKit();

    assert.equal( kit.format.number( 1234.5, { digits: 1, unit: 'km' } ), '1,234.5 km' );
    assert.equal( kit.format.number( 7 ), '7' );
    assert.equal( kit.format.duration( 65 ), '1 h 5 min' );
    assert.equal( kit.format.duration( 42.4 ), '42 min' );
    assert.equal( kit.format.clock( 5.5 ), '5:30' );
    assert.equal( kit.format.clock( 65.25 ), '1:05:15' );
    assert.throws( () => kit.format.number( 'many' ), wrongUse( 'format.number' ) );
    assert.throws( () => kit.format.date( now, 'fortnight' ), wrongUse( 'format.date' ) );
    assert.throws( () => kit.format.date( 'last Tuesday' ), wrongUse( 'format.date' ) );
} );

// ---- Parts ------------------------------------------------------------------------------------

test( 'a figure shows its value with unit and digits, and its change signed and judged', () =>
{
    const { kit } = runKit();
    const up = kit.figure( { label: 'This week', value: 28.44, unit: 'km', digits: 1, change: 4, against: 'on last week' } );
    const slower = kit.figure( { label: 'Pace', value: '5:32', change: 0.2, better: 'down', digits: 1 } );
    const plain = kit.figure( { label: 'Runs', value: 17 } );

    assert.equal( up.one( '.kit-figure-value' ).textContent, '28.4 km' );
    assert.equal( up.one( '.kit-figure-label' ).textContent, 'This week' );
    assert.equal( up.one( '.kit-figure-change' ).textContent, '+4.0 km on last week' );
    assert.ok( up.one( '.kit-good' ) !== null );
    assert.equal( slower.one( '.kit-figure-change' ).textContent, '+0.2' );
    assert.ok( slower.one( '.kit-bad' ) !== null );
    assert.equal( plain.one( '.kit-figure-change' ), null );
    assert.equal( kit.figure( { label: 'Drop', value: 3, change: -2 } ).one( '.kit-figure-change' ).textContent, '−2' );
    assert.equal( kit.figures( [ { label: 'A', value: 1 }, { label: 'B', value: 2 } ] ).all( '.kit-figure' ).length, 2 );
    assert.throws( () => kit.figure( { value: 3 } ), wrongUse( 'figure' ) );
    assert.throws( () => kit.figure( { label: 'A', value: 3, change: '4' } ), wrongUse( 'figure' ) );
    assert.throws( () => kit.figure( { label: 'A', value: 3, better: 'more' } ), wrongUse( 'figure' ) );
    assert.throws( () => kit.figures( [] ), wrongUse( 'figures' ) );
} );

test( 'a table draws a row a record, each cell in its column\'s format, number-like columns to the end', () =>
{
    const { kit } = runKit();
    const made = kit.table( {
        columns: [
            { key: 'name', label: 'Name' },
            { key: 'kilometres', label: 'Distance', format: 'number', digits: 1, unit: 'km' },
            { key: 'minutes', label: 'Time', format: 'duration' },
            { key: 'pace', label: 'Pace', format: 'clock', unit: '/km' },
            { key: 'name', label: 'Shout', format: ( value, row ) => value.toUpperCase() + row.minutes }
        ],
        rows: [ { name: 'easy', kilometres: 8, minutes: 46, pace: 5.75 }, { name: 'long', kilometres: 18.25, minutes: 110 } ]
    } );
    const cells = made.all( 'tr' ).map( ( line ) => line.children.map( ( cell ) => cell.textContent ) );

    assert.deepEqual( cells, [
        [ 'Name', 'Distance', 'Time', 'Pace', 'Shout' ],
        [ 'easy', '8.0 km', '46 min', '5:45 /km', 'EASY46' ],
        [ 'long', '18.3 km', '1 h 50 min', '', 'LONG110' ]
    ] );
    assert.deepEqual( made.all( 'th' ).map( ( cell ) => cell.className ), [ 'kit-start', 'kit-end', 'kit-end', 'kit-end', 'kit-start' ] );
    assert.equal( kit.table( { columns: [ { key: 'a', label: 'A' } ], rows: [], empty: 'No runs yet.' } ).textContent, 'No runs yet.' );
    assert.throws( () => kit.table( { columns: [ { key: 'a' } ], rows: [] } ), wrongUse( 'table' ) );
    assert.throws( () => kit.table( { columns: [ { key: 'a', label: 'A', format: 'money' } ], rows: [ { a: 1 } ] } ), /no format "money"/ );
    assert.throws( () => kit.table( { columns: [ { key: 'a', label: 'A' } ], rows: [ 3 ] } ), wrongUse( 'table' ) );
} );

test( 'a list draws its items, and says so when it has none', () =>
{
    const { kit } = runKit();
    const made = kit.list( { items: [ { title: 'Long run', detail: 'Sunday', meta: '18 km' }, { title: 'Easy' } ] } );

    assert.deepEqual( made.all( '.kit-list-title' ).map( ( node ) => node.textContent ), [ 'Long run', 'Easy' ] );
    assert.equal( made.all( '.kit-list-meta' ).length, 1 );
    assert.equal( kit.list( { items: [] } ).textContent, 'Nothing yet.' );
    assert.throws( () => kit.list( { items: [ { detail: 'no title' } ] } ), wrongUse( 'list' ) );
} );

test( 'a form gives its values to the app by name, numbers as numbers, and sends nothing', () =>
{
    const { kit } = runKit();
    const given = [];
    const made = kit.form( {
        fields: [
            { name: 'longer', label: 'Longer than', type: 'number', value: 10 },
            { name: 'kind', label: 'Kind', type: 'choice', choices: [ 'any', { value: 'long', label: 'Long runs' } ] },
            { name: 'words', label: 'Words' }
        ],
        submit: 'Show',
        onSubmit: ( values ) => given.push( values )
    } );
    const inputs = made.all( '.kit-input' );

    // The frame has no forms, so a submit event never comes: the button and Enter in a field are what give.
    assert.notEqual( made.tagName, 'FORM' );
    assert.equal( made.one( 'button' ).type, 'button' );
    inputs[ 1 ].value = 'long';
    made.one( 'button' ).dispatch( 'click' );
    inputs[ 0 ].value = '';
    assert.equal( inputs[ 0 ].dispatch( 'keydown', { key: 'Enter' } ), true, 'Enter is the form\'s, not the page\'s' );
    inputs[ 0 ].dispatch( 'keydown', { key: 'a' } );
    assert.deepEqual( plain( given ), [ { longer: 10, kind: 'long', words: '' }, { longer: null, kind: 'long', words: '' } ] );
    assert.deepEqual( made.all( 'option' ).map( ( option ) => [ option.value, option.textContent ] ), [ [ 'any', 'any' ], [ 'long', 'Long runs' ] ] );
    assert.equal( made.one( 'button' ).textContent, 'Show' );
    assert.throws( () => kit.form( { fields: [ { name: 'a', label: 'A', type: 'file' } ], onSubmit() {} } ), wrongUse( 'form' ) );
    assert.throws( () => kit.form( { fields: [ { name: 'a', label: 'A' } ] } ), wrongUse( 'form' ) );
    assert.throws( () => kit.form( { fields: [ { name: 'a', label: 'A', type: 'choice' } ], onSubmit() {} } ), wrongUse( 'form' ) );
} );

const days = ( count, value ) => Array.from( { length: count }, ( _, index ) => ( { at: Date.UTC( 2026, 10, 1 + index ), value: value( index ) } ) );

test( 'bars stand on zero, one a point, the last marked and labelled when asked', () =>
{
    const { kit } = runKit();
    const made = kit.chart( { kind: 'bars', unit: 'km', digits: 0, highlight: 'last', series: [ { name: 'Distance', points: days( 5, ( index ) => 20 + 3 * index ) } ] } );
    const bars = made.all( 'path' ).filter( ( path ) => path.className.includes( 'kit-bar' ) );
    const axis = made.all( 'text' ).filter( ( text ) => text.className === 'kit-axis' ).map( ( text ) => text.textContent );

    assert.equal( bars.length, 5 );
    assert.deepEqual( bars.map( ( bar ) => bar.className.includes( 'kit-emphasis' ) ), [ false, false, false, false, true ] );
    assert.equal( made.one( '.kit-value' ).textContent, '32 km' );
    assert.deepEqual( axis.slice( 0, 5 ), [ '0 km', '10 km', '20 km', '30 km', '40 km' ] );
    assert.ok( made.one( '.kit-baseline' ) !== null );
    assert.equal( made.one( '.kit-legend' ), null, 'one series needs no legend' );
} );

test( 'a line starts at its data, and two are told apart by dash, legend and name', () =>
{
    const { kit } = runKit();
    const one = kit.chart( { series: [ { name: 'Pace', points: days( 6, ( index ) => 5.5 - 0.05 * index ) } ], format: 'clock' } );
    const two = kit.chart( { series: [ { name: 'Easy', points: days( 4, () => 6 ) }, { name: 'Long', points: days( 4, () => 18 ) } ] } );
    const many = kit.chart( { series: [ { name: 'Every day', points: days( 40, ( index ) => index ) } ], highlight: 'last' } );

    assert.ok( !one.all( '.kit-axis' ).some( ( text ) => text.textContent === '0:00' ), 'a pace line does not start at zero' );
    assert.deepEqual( two.all( '.kit-line' ).map( ( line ) => line.className ), [ 'kit-line kit-series-0', 'kit-line kit-series-1' ] );
    assert.deepEqual( two.all( '.kit-direct' ).map( ( text ) => text.textContent ), [ 'Easy', 'Long' ] );
    assert.equal( two.all( '.kit-legend-key' ).length, 2 );
    assert.equal( many.all( '.kit-marker' ).length, 1, 'only the marked point of a long line has a marker' );
    assert.equal( one.all( '.kit-marker' ).length, 6 );
} );

test( 'a chart refuses what it cannot draw honestly, in words naming the chart', () =>
{
    const { kit } = runKit();
    const series = ( name ) => ( { name, points: days( 3, () => 1 ) } );

    assert.throws( () => kit.chart( { series: [ series( 'a' ), series( 'b' ), series( 'c' ) ] } ), /at most 2 series/ );
    assert.throws( () => kit.chart( { kind: 'bars', series: [ series( 'a' ), series( 'b' ) ] } ), /bars take one series/ );
    assert.throws( () => kit.chart( { kind: 'pie', series: [ series( 'a' ) ] } ), wrongUse( 'chart' ) );
    assert.throws( () => kit.chart( { series: [ { name: 'a', points: [ { at: 'soon', value: 1 } ] } ] } ), /not a date/ );
    assert.throws( () => kit.chart( { series: [ { name: 'a', points: [ { at: now, value: Number.NaN } ] } ] } ), wrongUse( 'chart' ) );
    assert.throws( () => kit.chart( { series: [ { name: 'a', points: [] } ] } ), /has no points/ );
} );

test( 'a route is drawn inside its picture, true to its shape, with a scale', () =>
{
    const { kit } = runKit();
    // A line 2 km due north at 60 degrees north, then 2 km due east: an L, as tall as it is wide.
    const north = 2000 / 111320;
    const east = 2000 / ( 111320 * Math.cos( 60 * Math.PI / 180 ) );
    const made = kit.route( { points: [ [ 60, 10 ], [ 60 + north, 10 ], [ 60 + north, 10 + east ] ] } );
    const path = made.one( '.kit-route-line' ).getAttribute( 'd' );
    const corners = [ ...path.matchAll( /[ML]([\d.]+) ([\d.]+)/g ) ].map( ( match ) => [ Number( match[ 1 ] ), Number( match[ 2 ] ) ] );
    const tall = Math.abs( corners[ 0 ][ 1 ] - corners[ 1 ][ 1 ] );
    const wide = Math.abs( corners[ 2 ][ 0 ] - corners[ 1 ][ 0 ] );

    assert.equal( corners.length, 3 );
    assert.ok( Math.abs( tall - wide ) < 1, 'north and east at the same scale: ' + tall + ' against ' + wide );
    assert.ok( corners.every( ( [ x, y ] ) => x >= 0 && x <= 640 && y >= 0 && y <= 260 ) );
    assert.ok( made.all( 'text' ).some( ( text ) => /^\d+(\.\d+)? km$/.test( text.textContent ) ) );
    assert.ok( made.all( 'text' ).some( ( text ) => text.textContent === 'Finish' ) );
    assert.ok( kit.route( { points: [ [ 0, 0 ], [ 0.01, 0 ], [ 0, 0.000001 ] ] } ).all( 'text' ).some( ( text ) => text.textContent === 'Start and finish' ) );
    assert.ok( kit.route( { points: [ { lat: 0, lon: 0 }, { lat: 0.1, lon: 0 } ], unit: 'mi' } ).all( 'text' ).some( ( text ) => / mi$/.test( text.textContent ) ) );
    assert.throws( () => kit.route( { points: [ [ 0, 0 ] ] } ), wrongUse( 'route' ) );
    assert.throws( () => kit.route( { points: [ [ 0, 0 ], [ 95, 0 ] ] } ), wrongUse( 'route' ) );
} );

// ---- The conversation with the window -----------------------------------------------------------

/** The kit with a window to talk to: what it posts, and a way to answer it. */
function withWindow()
{
    const posted = [];
    const listeners = [];
    const parent = { postMessage: ( message ) => posted.push( message ) };
    const extra = { parent, addEventListener: ( type, listener ) => listeners.push( listener ) };
    const running = runKit( extra );
    const say = ( data ) => listeners.forEach( ( listener ) => listener( { source: parent, data } ) );

    return { ...running, posted, say };
}

// What the kit made, in this realm's objects: a frame's objects are not this test's, so compare their contents.
const plain = ( value ) => JSON.parse( JSON.stringify( value ) );

const settle = () => new Promise( ( resolve ) => setImmediate( resolve ) );

test( 'the kit says hello as MCP Apps asks, takes the window\'s context, draws, then says it is initialized', async () =>
{
    const { kit, document, posted, say } = withWindow();
    const drawn = [];

    kit.start( { name: 'Running', version: 2 }, ( root, context ) =>
    {
        drawn.push( context );
        root.append( kit.note( kit.format.number( 1.5, { digits: 1 } ) ) );
    } );

    assert.equal( posted.length, 1 );
    assert.equal( posted[ 0 ].method, 'ui/initialize' );
    assert.deepEqual( plain( posted[ 0 ].params.appInfo ), { name: 'Running', version: '2' } );
    say( { jsonrpc: '2.0', id: posted[ 0 ].id, result: { hostContext: { theme: 'dark', locale: 'de-DE', timeZone: 'Europe/Berlin',
        styles: { variables: { '--color-text-primary': '#eee', 'color': 'red' } } } } } );
    await settle();
    assert.deepEqual( plain( drawn ), [ { locale: 'de-DE', timeZone: 'Europe/Berlin', theme: 'dark' } ] );
    assert.equal( document.body.one( '.kit-note' ).textContent, '1,5' );
    assert.equal( document.documentElement.style.getPropertyValue( '--color-text-primary' ), '#eee' );
    assert.equal( document.documentElement.style.getPropertyValue( 'color' ), '', 'only variables are taken' );
    assert.equal( document.documentElement.dataset.theme, 'dark' );
    assert.equal( posted[ 1 ].method, 'ui/notifications/initialized' );
    say( { jsonrpc: '2.0', method: 'ui/notifications/host-context-changed', params: { theme: 'light' } } );
    assert.equal( document.documentElement.dataset.theme, 'light' );
    say( { jsonrpc: '2.0', id: 'teardown-1', method: 'ui/resource-teardown', params: {} } );
    assert.deepEqual( plain( posted[ posted.length - 1 ] ), { jsonrpc: '2.0', id: 'teardown-1', result: {} } );
    assert.throws( () => kit.start( { name: 'Again' }, () => {} ), wrongUse( 'start' ) );
} );

test( 'an app that fails to draw shows what went wrong in its place and tells the window', async () =>
{
    const { kit, document, posted, say } = withWindow();

    kit.start( { name: 'Broken' }, () => kit.chart( { series: [] } ) );
    say( { jsonrpc: '2.0', id: posted[ 0 ].id, result: { hostContext: {} } } );
    await settle();

    const told = posted.find( ( message ) => message.method === 'notifications/message' );

    assert.match( document.body.one( '.kit-problem' ).textContent, /This app could not be drawn\.kit\.chart: series is a list/ );
    assert.equal( told.params.level, 'error' );
    assert.match( told.params.data, /^kit\.chart: / );
    assert.ok( posted.some( ( message ) => message.method === 'ui/notifications/initialized' ), 'a broken app still finishes its hello' );
} );

test( 'what an app reports is recorded by the page, cut to a line\'s length', () =>
{
    const recorded = [];
    const host = createAppHost( { html: '<p></p>', post() {}, record: ( entry ) => recorded.push( entry ), context: () => ( {} ) } );

    host.receive( { jsonrpc: '2.0', method: 'notifications/message', params: { level: 'error', data: 'x'.repeat( saidLimit + 50 ) } } );
    host.receive( { jsonrpc: '2.0', method: 'notifications/message', params: { data: { part: 'chart' } } } );

    const said = recorded.filter( ( entry ) => entry.said !== undefined );

    assert.equal( said[ 0 ].level, 'error' );
    assert.equal( said[ 0 ].said.length, saidLimit );
    assert.deepEqual( said[ 1 ], { direction: 'in', method: 'notifications/message', level: 'info', said: '{"part":"chart"}' } );
} );

// ---- The page's state, and the Running app drawn with the kit -------------------------------------

test( 'the page keeps the kit an app was written for, and none for an app drawn without it', () =>
{
    const opened = { ...createInitialState(), place: 'project', projectId: 'project-a' };
    const withKit = reduce( opened, { type: 'app.loaded', project: 'project-a', app: { name: 'A', html: '<p></p>', kit: 1 } } );
    const without = reduce( opened, { type: 'app.loaded', project: 'project-a', app: { name: 'A', html: '<p></p>' } } );

    assert.equal( projectApp( withKit ).kit, 1 );
    assert.equal( projectApp( without ).kit, null );
} );

test( 'the Running app, drawn with the kit, opens on its Overview, and each tab and a run\'s own page draw, each told to Mila', async () =>
{
    const html = runningApp( now );
    const data = /<script type="application\/json" id="data">(.*?)<\/script>/s.exec( html )[ 1 ];
    const appScript = /<script>(.*?)<\/script><\/body>/s.exec( html )[ 1 ];
    const { document, context, posted, say } = withWindow();
    const told = () => posted.filter( ( message ) => message.method === 'ui/update-model-context' ).map( ( message ) => plain( message.params ) );

    assert.ok( !appScript.includes( 'postMessage' ), 'the app leaves the conversation to the kit' );
    document.getElementById = ( id ) => ( id === 'data' ? { textContent: data } : null );
    vm.runInContext( appScript, context );
    say( { jsonrpc: '2.0', id: posted[ 0 ].id, result: { hostContext: { locale: 'en-GB', timeZone: 'UTC' } } } );
    await settle();

    const root = document.body;
    const tabs = root.all( '.kit-tab' );

    assert.equal( root.one( '.kit-problem' ), null, root.one( '.kit-problem' )?.textContent );
    assert.deepEqual( tabs.map( ( tab ) => tab.textContent ), [ 'Overview', 'Runs', 'Training' ] );
    assert.equal( tabs[ 0 ].getAttribute( 'aria-current' ), 'page' );
    assert.equal( root.all( '.kit-figure' ).length, 3 );
    assert.equal( root.all( '.kit-chart' ).length, 2 );
    assert.equal( told().at( -1 ).structuredContent.page, 'overview' );
    assert.match( told().at( -1 ).content[ 0 ].text, /km this week/ );

    tabs[ 1 ].dispatch( 'click' );
    await settle();
    assert.equal( root.one( '.kit-table' ).all( 'tr' ).length, seedRuns( now ).length + 1 );
    assert.equal( tabs[ 1 ].getAttribute( 'aria-current' ), 'page' );

    root.one( '.kit-table' ).all( '.kit-row-link' )[ 0 ].dispatch( 'click' );
    await settle();

    const newest = seedRuns( now ).at( -1 );

    assert.equal( root.all( '.kit-route' ).length, 1 );
    assert.equal( root.all( '.kit-figure' ).length, 4 );
    assert.equal( tabs[ 1 ].getAttribute( 'aria-current' ), 'page', 'a run\'s page is within Runs' );
    assert.deepEqual( told().at( -1 ).structuredContent, { page: 'run', params: { date: newest.date } } );
    assert.match( told().at( -1 ).content[ 0 ].text, new RegExp( newest.kilometres.toFixed( 1 ) + ' km' ) );

    root.one( '.kit-back' ).dispatch( 'click' );
    await settle();
    assert.equal( told().at( -1 ).structuredContent.page, 'runs' );

    tabs[ 2 ].dispatch( 'click' );
    await settle();
    assert.equal( root.all( '.kit-line' ).length, 2, 'long runs and the rest, two lines' );

    // Mila shows the app a page, as when it opens again where the person was.
    say( { jsonrpc: '2.0', method: 'ui/notifications/tool-input', params: { arguments: { page: 'run', params: { date: newest.date } } } } );
    await settle();
    assert.equal( root.all( '.kit-route' ).length, 1 );
    assert.equal( told().at( -1 ).structuredContent.page, 'run' );
    assert.ok( !posted.some( ( message ) => message.method === 'notifications/message' ) );
} );

test( 'pages refuse what they cannot show, in words naming the part', () =>
{
    const { kit, document } = runKit();
    const root = document.createElement( 'main' );
    const draw = () => {};

    assert.throws( () => kit.open( 'runs' ), wrongUse( 'open' ) );
    assert.throws( () => kit.pages( root, [ { id: 'run', name: 'Run', of: 'runs', draw } ] ), wrongUse( 'pages' ) );
    assert.throws( () => kit.pages( root, [ { id: 'Runs!', name: 'Runs', draw } ] ), wrongUse( 'pages' ) );
    assert.throws( () => kit.pages( root, [ { id: 'a', name: 'A', draw }, { id: 'a', name: 'B', draw } ] ), /two pages are called "a"/ );
    assert.throws( () => kit.pages( root, [ { id: 'a', name: 'A', draw }, { id: 'b', name: 'B', of: 'c', draw } ] ), /"c" is not one/ );

    kit.pages( root, [ { id: 'a', name: 'A', draw }, { id: 'b', name: 'B', of: 'a', draw } ] );
    assert.throws( () => kit.pages( root, [ { id: 'c', name: 'C', draw } ] ), /one set of pages/ );
    assert.throws( () => kit.open( 'nowhere' ), /no page called "nowhere"/ );
    assert.equal( root.all( '.kit-tab' ).length, 1, 'an item\'s page is not a tab' );
} );

test( 'a page that fails to draw shows why in its own place, and the tabs stay', async () =>
{
    const { kit, document } = runKit( { parent: { postMessage() {} } } );
    const root = document.createElement( 'main' );

    await kit.pages( root, [ { id: 'a', name: 'A', draw: ( page ) => page.append( kit.note( 'fine' ) ) },
        { id: 'b', name: 'B', draw: () => kit.chart( {} ) } ] );
    await kit.open( 'b' );

    assert.match( root.one( '.kit-page-body' ).textContent, /^This page could not be drawn\.kit\.chart: series is a list/ );
    assert.equal( root.all( '.kit-tab' ).length, 2 );
} );
