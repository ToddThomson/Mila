// The window's check of a new version of a project's app (AssistantProjectApps.md 4.6, step 4): the kit's own script run
// in Node over a stand-in for the DOM, with the check's host between it and the test, so a version that draws passes, and
// one that throws, calls a tool it does not name, or never starts is refused with words the model can act on.

import { test } from 'node:test';
import assert from 'node:assert/strict';
import vm from 'node:vm';
import { readFileSync } from 'node:fs';

import { createAppCheck, checkLoadMilliseconds, checkSettleMilliseconds } from '../app-checks.js';
import { createAppCalls } from '../app-calls.js';
import { createFakeDocument } from './fake-document.js';

const kitScript = readFileSync( new URL( '../app-kit/kit.js', import.meta.url ), 'utf8' );
const plain = ( value ) => JSON.parse( JSON.stringify( value ) );
const settle = async () =>
{
    for ( let turn = 0; turn < 20; turn = turn + 1 )
        await new Promise( ( resolve ) => setImmediate( resolve ) );
};

/**
 * A check of @p appScript, its tools @p tools, run with the kit in a context of its own; its timers are the test's to
 * fire, and its data tools answer from @p answers.
 */
function startCheck( appScript, tools, answers = {} )
{
    const timers = [];
    const listeners = [];
    const others = [];
    const outcome = { problems: null, gone: false, asked: [] };
    let check = null;
    const parent = { postMessage: ( message ) => check.receive( plain( message ) ) };
    const context = vm.createContext( { document: createFakeDocument(), parent,
        addEventListener: ( type, listener ) => ( type === 'message' ? listeners : others ).push( { type, listener } ) } );
    const say = ( data ) => listeners.forEach( ( { listener } ) => listener( { source: parent, data } ) );

    check = createAppCheck( {
        request: { id: 'check-1', project: 'project-a', tools },
        html: '<p>composed</p>',
        post: ( message ) => setImmediate( () => say( message ) ),
        call: ( tool, args ) =>
        {
            outcome.asked.push( tool );

            return Promise.resolve( answers[ tool ] ?? { problem: 'no answer for ' + tool } );
        },
        done: ( problems ) => { outcome.problems = problems; },
        gone: () => { outcome.gone = true; },
        context: () => ( { theme: 'light', locale: 'en-GB', timeZone: 'UTC' } ),
        schedule: ( callback, milliseconds ) => { timers.push( { callback, milliseconds, cancelled: false } ); return timers.length; },
        cancel: ( handle ) => { if ( handle !== null && handle !== undefined && timers[ handle - 1 ] ) timers[ handle - 1 ].cancelled = true; }
    } );

    // The proxy says it is ready, as the window's frame would, before the app's document runs in it.
    check.receive( { jsonrpc: '2.0', method: 'ui/notifications/sandbox-proxy-ready', params: {} } );
    vm.runInContext( kitScript, context );

    const fire = ( milliseconds ) => timers.filter( ( timer ) => timer.milliseconds === milliseconds && !timer.cancelled ).forEach( ( timer ) =>
    {
        timer.cancelled = true;
        timer.callback();
    } );
    const raise = ( type, event ) => others.filter( ( entry ) => entry.type === type ).forEach( ( { listener } ) => listener( event ) );

    return { check, context, outcome, fire, raise, run: ( script ) => vm.runInContext( script, context ) };
}

test( 'a version that draws, calling only the tools it names, passes with no problem once it has settled', async () =>
{
    const started = startCheck( '', [ 'list_records' ], { list_records: { result: { records: [ { title: 'Rent' } ], more: 0 } } } );

    started.run( `kit.start( { name: 'Spending', version: 1 }, async ( root ) =>
    {
        const listed = await kit.call( 'list_records', {} );
        root.append( kit.note( listed.records[ 0 ].title ) );
    } );` );
    await settle();

    assert.deepEqual( started.outcome.asked, [ 'list_records' ] );
    assert.equal( started.outcome.problems, null, 'not over until a late error would have arrived' );

    started.fire( checkSettleMilliseconds );
    await settle();
    assert.deepEqual( started.outcome.problems, [] );
    assert.ok( started.outcome.gone, 'its frame goes once the app has answered its teardown' );
} );

test( 'every tab is drawn before a version passes: one that cannot be drawn refuses it, an item\'s page is not tried', async () =>
{
    // As Mila wrote one on Claude's first-run drive (2026-12-12): the first tab drew, Transactions could not.
    const pages = ( transactions ) => `kit.start( { name: 'Spending', version: 1 }, ( root ) => kit.pages( root, [
        { id: 'overview', name: 'Overview', draw: ( page ) => page.append( kit.note( 'total' ) ) },
        { id: 'transactions', name: 'Transactions', draw: ( page ) => page.append( ${ transactions } ) },
        { id: 'item', name: 'Item', of: 'transactions', draw: ( page, params ) => page.append( kit.note( params.missing.name ) ) } ] ) );`;
    const broken = startCheck( '', [] );

    broken.run( pages( `kit.table( { columns: [ { key: 'a', label: 'A', align: 'middle' } ], rows: [] } )` ) );
    await settle();
    broken.fire( checkSettleMilliseconds );
    await settle();
    assert.equal( broken.outcome.problems, null, 'the second tab is still being drawn' );
    broken.fire( checkSettleMilliseconds );
    await settle();
    assert.ok( broken.outcome.problems.some( ( problem ) => /^kit\.table: a column's align/.test( problem ) ), JSON.stringify( broken.outcome.problems ) );

    const whole = startCheck( '', [] );

    whole.run( pages( `kit.table( { columns: [ { key: 'a', label: 'A', align: 'right' } ], rows: [] } )` ) );
    await settle();
    whole.fire( checkSettleMilliseconds );
    await settle();
    whole.fire( checkSettleMilliseconds );
    await settle();
    assert.deepEqual( whole.outcome.problems, [], 'every tab drew, "right" taken for end, and the item\'s page was not tried' );
} );

test( 'a version whose page throws, or that calls a tool it does not name, is refused with what went wrong', async () =>
{
    const started = startCheck( '', [ 'list_records' ] );

    started.run( `kit.start( { name: 'Spending', version: 1 }, async ( root ) =>
    {
        await kit.call( 'read_record', { id: 'x' } );
    } );` );
    await settle();
    started.fire( checkSettleMilliseconds );
    await settle();

    assert.deepEqual( started.outcome.asked, [], 'a tool its tools do not name never reaches the session' );
    assert.ok( started.outcome.problems.some( ( problem ) => /calls read_record, which its tools do not name/.test( problem ) ), started.outcome.problems.join( '; ' ) );
    assert.ok( started.outcome.problems.some( ( problem ) => /^kit\.call\( read_record \)/.test( problem ) ), 'the kit\'s own words for the draw that failed' );
} );

test( 'an error the app did not catch is a problem, and so is a refusal by the session', async () =>
{
    const started = startCheck( '', [ 'read_record' ], { read_record: { problem: 'There is no record x in this project.' } } );

    started.run( `kit.start( { name: 'Spending', version: 1 }, async ( root ) =>
    {
        kit.call( 'read_record', { id: 'x' } ).catch( () => {} );
        root.append( kit.note( 'drawn' ) );
    } );` );
    started.raise( 'error', { message: 'Uncaught ReferenceError: rows is not defined' } );
    await settle();
    started.fire( checkSettleMilliseconds );
    await settle();

    assert.ok( started.outcome.problems.includes( 'Uncaught ReferenceError: rows is not defined' ), started.outcome.problems.join( '; ' ) );

    // A mistake models are known to make comes with its fix in words.
    const destructured = startCheck( '', [] );

    destructured.raise( 'error', { message: 'Uncaught SyntaxError: Malformed arrow function parameter list' } );
    await settle();
    destructured.fire( checkLoadMilliseconds );
    await settle();
    assert.ok( destructured.outcome.problems.includes( 'Uncaught SyntaxError: Malformed arrow function parameter list -- a destructured parameter needs '
        + 'parentheses: write ( [ key, value ] ) => ..., not [ key, value ] => ...' ), destructured.outcome.problems.join( '; ' ) );
    assert.ok( started.outcome.problems.includes( 'A data tool\'s call was refused: There is no record x in this project.' ), started.outcome.problems.join( '; ' ) );
} );

test( 'a version that never calls kit.start, or never finishes its first page, is refused when its time is up', async () =>
{
    const silent = startCheck( '', [] );

    silent.run( 'const rows = [];' );
    await settle();
    silent.fire( checkLoadMilliseconds );
    assert.deepEqual( silent.outcome.problems, [ 'The app never started: its script did not call kit.start, or failed before it did.' ] );

    const slow = startCheck( '', [ 'list_records' ], { list_records: new Promise( () => {} ) } );

    slow.run( `kit.start( { name: 'Spending', version: 1 }, async () => { await kit.call( 'list_records', {} ); } );` );
    await settle();
    slow.fire( checkLoadMilliseconds );
    assert.match( slow.outcome.problems[ 0 ], /did not finish drawing its first page/ );
} );

// Todd's first run, 2026-12-12: the model read a record's content from list_records, round after round.
test( 'a refused version is told what its data calls gave, so the model sees what its code read', async () =>
{
    const listed = { result: { project: 'Household spending', records: [ { id: 'r1', kind: 'table', summary: { rows: 74, columns: [ { name: 'Date' } ] } } ], more: 0 } };
    const started = startCheck( '', [ 'list_records' ], { list_records: listed } );

    started.run( `kit.start( { name: 'Spending', version: 1 }, async ( root ) =>
    {
        const listed = await kit.call( 'list_records', { kind: 'table' } );
        root.append( kit.note( String( listed.records[ 0 ].content.rows.length ) ) );
    } );` );
    await settle();
    started.fire( checkSettleMilliseconds );
    await settle();

    const problems = started.outcome.problems;

    assert.ok( problems.some( ( problem ) => /reading 'rows'/.test( problem ) ), problems.join( '; ' ) );
    assert.ok( problems.includes( 'For reference, kit.call( \'list_records\' ) gave { project, records: [ { id, kind, summary: { ... } }, ... ], more }.' ),
        problems.join( '; ' ) );
} );

test( 'a version that passes is told nothing of its calls', async () =>
{
    const started = startCheck( '', [ 'list_records' ], { list_records: { result: { records: [], more: 0 } } } );

    started.run( `kit.start( { name: 'Spending', version: 1 }, async ( root ) => { await kit.call( 'list_records', {} ); root.append( kit.note( 'none' ) ); } );` );
    await settle();
    started.fire( checkSettleMilliseconds );
    await settle();
    assert.deepEqual( started.outcome.problems, [] );
} );

test( 'a check\'s call carries the tools its app.json would name, since that file is not written yet', () =>
{
    const sent = [];
    const calls = createAppCalls( { send: ( message ) => sent.push( message ), schedule: () => 1, cancel: () => {} } );

    calls.call( 'project-a', 'list_records', {}, [ 'list_records' ] );
    calls.call( 'project-a', 'list_records', {} );

    assert.deepEqual( sent[ 0 ].tools, [ 'list_records' ] );
    assert.equal( 'tools' in sent[ 1 ], false, 'the shown app\'s calls are gated by its app.json on disk' );
} );
