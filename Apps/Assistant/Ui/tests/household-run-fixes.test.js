// What Todd's household spending run asked for (2026-12-13): a call opened says what it found in a line with the many
// things a click deeper, never the tool's raw result; tries keep what became of each; a step the session closed shows
// as closed; and what the app placed before the reply is not Mila's work.

import { test } from 'node:test';
import assert from 'node:assert/strict';

import { resultView, recordText } from '../views/call-results.js';
import { foldedTries } from '../views/transcript.js';
import { planRunSections, isPlanCall } from '../state.js';

const call = ( id, name, fields = {} ) => ( { kind: 'tool', id, name, arguments: '{}', result: 'ok', isError: false, choices: null, ...fields } );

const listed = JSON.stringify( { project: 'Household spending', more: 0, records: [ { id: 'r1', original: 'spending.csv', kind: 'table',
    when: { start: '2026-09-01T00:00:00.000Z', end: '2026-11-30T00:00:00.000Z' }, summary: { rows: 74, columns: [] } } ] } );

test( 'records found are counted in a line, each a click deeper with its file, kind, size and time', () =>
{
    const view = resultView( call( 'l', 'list_records', { result: listed } ) );

    assert.equal( view.line, '1 record' );
    assert.deepEqual( view.items, [ 'spending.csv · table · 74 rows · Sep 1, 2026 to Nov 30, 2026' ] );
    assert.equal( recordText( { id: 'r2' } ), 'r2' );
} );

test( 'a table read is its rows counted, the rows a click deeper', () =>
{
    const read = JSON.stringify( { id: 'r1', content: { columns: [ 'Date', 'Category', 'Amount' ], rows: [ [ '2026-09-01', 'Rent', 1850 ],
        [ '2026-09-01', 'Groceries', 68.23 ] ] } } );
    const view = resultView( call( 'r', 'read_record', { result: read } ) );

    assert.equal( view.line, '2 rows of Date, Category, Amount' );
    assert.deepEqual( view.items, [ '2026-09-01 · Rent · 1850', '2026-09-01 · Groceries · 68.23' ] );
} );

test( 'a plan\'s calls show no result: what they answer is for the model', () =>
{
    const made = call( 'p', 'make_plan', { result: 'The plan of 2 steps is shown to the user, and step 1 is in progress: do its work now.' } );

    assert.equal( resultView( made ).line, '' );
    assert.ok( isPlanCall( 'make_plan' ) && isPlanCall( 'propose_plan' ), 'a chat stored with the old name keeps its plan' );
} );

test( 'a version of the app that would not draw says so, why a click deeper; tries keep each outcome', () =>
{
    const noKit = call( 'a', 'write_app', { isError: true, result: 'Error: tool \'write_app\' failed: The app does not call kit.start, so it '
        + 'would never start: an app is written with the kit.' } );
    const refused = call( 'b', 'write_app', { isError: true, result: 'Error: tool \'write_app\' failed: The new version was not kept, since it '
        + 'does not load as it should:\n- kit.pages: page "detail" names in "of" the id of the tab it opens from\n- For reference, kit.call gave {}.' } );
    const late = call( 'c', 'write_app', { isError: true, result: 'Error: tool \'write_app\' failed: This version was not checked or kept: 3 '
        + 'versions were already refused in this reply.' } );

    assert.equal( resultView( noKit ).line, 'It was not written with the parts apps are made of.' );
    assert.deepEqual( resultView( refused ).items, [ 'kit.pages: page "detail" names in "of" the id of the tab it opens from' ] );

    const folded = foldedTries( [ noKit, refused, late ] );
    const view = resultView( late, folded.earlier.get( 'c' ) );

    assert.equal( view.line, 'Not tried: three versions had already been turned down.' );
    assert.equal( view.itemsLabel, '3 tries' );
    assert.equal( view.items[ 0 ], 'Try 1: It was not written with the parts apps are made of.' );
    assert.match( view.items[ 1 ], /^Try 2: It would not draw, so it was not kept\. kit\.pages:/ );
} );

test( 'a call the app placed before the reply folds with nothing', () =>
{
    const folded = foldedTries( [ call( 'n', 'read_app', { placed: true, isError: true } ), call( 'm', 'read_app' ) ] );

    assert.equal( folded.hidden.size, 0 );
} );

test( 'a step the session closed as failed is drawn failed, though the reply never marked it', () =>
{
    const blocks = [ call( 'p', 'make_plan', { arguments: JSON.stringify( { steps: 'Write the app\nShow it' } ) } ),
        call( 'w', 'write_app', { isError: true } ), { kind: 'answer', id: 'said' } ];
    const sections = planRunSections( 'entry', blocks, [ { text: 'Write the app', status: 'failed' }, { text: 'Show it', status: 'pending' } ] );
    const steps = sections.filter( ( item ) => item.kind === 'step' );

    assert.equal( steps.length, 1 );
    assert.equal( steps[ 0 ].status, 'failed' );

    const open = planRunSections( 'entry', blocks, [ { text: 'Write the app', status: 'in_progress' }, { text: 'Show it', status: 'pending' } ] );

    assert.equal( open.find( ( item ) => item.kind === 'step' ).status, 'in_progress', 'a step the session holds open stays open' );
} );
