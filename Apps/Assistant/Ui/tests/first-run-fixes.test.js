// What Todd's first project-app runs asked for (AssistantProjectApps.md 12.2, 2026-12-12): tries at the same thing folded
// into one line, a failure told to the person without what was written for the model, a plan that starts its first step
// and can fail, and values by name drawn as bars.

import { test } from 'node:test';
import assert from 'node:assert/strict';
import vm from 'node:vm';
import { readFileSync } from 'node:fs';

import { foldedTries, foldedThoughts, failureText } from '../views/transcript.js';
import { planRunSections } from '../state.js';
import { createFakeDocument } from './fake-document.js';

const call = ( id, name, fields = {} ) => ( { kind: 'tool', id, name, arguments: '{}', result: 'ok', isError: false, choices: null, ...fields } );
const thought = ( id ) => ( { kind: 'thought', id, text: '...' } );

test( 'tries at the same tool fold into the last, counted, and a different call or Mila\'s words end a run', () =>
{
    const blocks = [ call( 'a', 'write_app', { isError: true } ), thought( 't1' ), call( 'b', 'write_app', { isError: true } ), thought( 't2' ),
        call( 'c', 'write_app', { isError: true } ), call( 'd', 'read_record' ), call( 'e', 'write_app' ) ];
    const folded = foldedTries( blocks );

    assert.deepEqual( [ ...folded.hidden ], [ 'a', 'b' ] );
    assert.equal( folded.tries.get( 'c' ), 3 );
    assert.equal( folded.tries.has( 'e' ), false, 'a try after another call is its own line' );

    const spoken = foldedTries( [ call( 'a', 'write_app', { isError: true } ), { kind: 'answer', id: 'w' }, call( 'b', 'write_app' ) ] );

    assert.equal( spoken.hidden.size, 0, 'what Mila said between them keeps both' );
    assert.equal( foldedTries( [ call( 'a', 'write_app' ), call( 'b', 'write_app' ) ] ).hidden.size, 0, 'a try that worked is not folded' );
} );

test( 'thoughts fold into the step they led to, passed on past a folded try; thoughts before words or still written stay', () =>
{
    const blocks = [ thought( 't1' ), call( 'a', 'read_app' ), thought( 't2' ), call( 'b', 'write_app', { isError: true } ), thought( 't3' ),
        thought( 't4' ), call( 'c', 'write_app' ), thought( 't5' ), { kind: 'answer', id: 'w' }, thought( 't6' ) ];
    const tries = foldedTries( blocks );
    const folded = foldedThoughts( blocks, tries.hidden );

    assert.deepEqual( [ ...folded.hidden ], [ 't1', 't2', 't3', 't4' ] );
    assert.deepEqual( folded.before.get( 'a' ).map( ( block ) => block.id ), [ 't1' ] );
    assert.equal( folded.before.has( 'b' ), false, 'a folded try is not drawn' );
    assert.deepEqual( folded.before.get( 'c' ).map( ( block ) => block.id ), [ 't2', 't3', 't4' ], 'the drawn try holds the tries\' thinking' );
} );

test( 'a failure is told to the person without the gate\'s prefix or the lines written for the model', () =>
{
    const result = 'Error: tool \'write_app\' failed: The new version was not kept, since it does not load as it should:\n'
        + '- kit.chart: not a date: "Rent"\n- For reference, kit.call( \'list_records\' ) gave { records }.\n'
        + 'The app is as it was. Fix these and call write_app again.\nThat is 3 versions refused in this reply: stop here.';

    assert.equal( failureText( result ), 'The new version was not kept, since it does not load as it should:\n- kit.chart: not a date: "Rent"' );
} );

test( 'a plan proposed starts its first step, and a step that failed starts nothing after it', () =>
{
    const blocks = [ call( 'p', 'propose_plan', { arguments: JSON.stringify( { steps: 'Build it\nCheck it' } ) } ), call( 'w', 'write_app', { isError: true } ),
        call( 'u', 'update_step', { arguments: JSON.stringify( { step: 1, status: 'failed' } ) } ), { kind: 'answer', id: 'said' }, call( 'x', 'read_app' ) ];
    const sections = planRunSections( 'entry', blocks, [ { text: 'Build it' }, { text: 'Check it' } ] );
    const steps = sections.filter( ( item ) => item.kind === 'step' );

    assert.equal( steps.length, 1 );
    assert.equal( steps[ 0 ].status, 'failed' );
    assert.deepEqual( steps[ 0 ].blocks.map( ( block ) => block.id ), [ 'w', 'u' ], 'the work after the proposal was step 1\'s' );
    assert.equal( sections.at( -1 ).block.id, 'x', 'nothing after a failed step is a step\'s' );
} );

test( 'values by name are bars, in the order given, each as long as its share of the largest', () =>
{
    const document = createFakeDocument();
    const context = vm.createContext( { document } );

    vm.runInContext( readFileSync( new URL( '../app-kit/kit.js', import.meta.url ), 'utf8' ), context );

    const kit = context.kit;
    const made = kit.bars( { items: [ { label: 'Rent', value: 1850 }, { label: 'Groceries', value: 925 } ], unit: '$', digits: 0 } );
    const fills = made.all( '.kit-bar-fill' );

    assert.deepEqual( made.all( '.kit-bar-label' ).map( ( label ) => label.textContent ), [ 'Rent', 'Groceries' ] );
    assert.equal( fills[ 0 ].style.width, '100%' );
    assert.equal( fills[ 1 ].style.width, '50%' );
    assert.throws( () => kit.bars( { items: [ { label: 'Rent', value: -1 } ] } ), /kit\.bars: a value is a number of 0 or more/ );
    assert.throws( () => kit.bars( { items: [ { value: 3 } ] } ), /kit\.bars: each item is \{ label, value \}/ );
    assert.equal( kit.bars( { items: [] } ).textContent, 'Nothing yet.' );
} );
