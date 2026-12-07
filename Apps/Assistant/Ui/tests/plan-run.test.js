// A plan's run drawn one section a step (MilaAssistant.md 3.1). Todd's walk, 2026-12-07: "the multi turn plans that
// Mila carries out should be condensed into a better flow to the user", from a reply of thirty lines for five steps.

import { test } from 'node:test';
import assert from 'node:assert/strict';
import { planRunSections } from '../state.js';

let next = 0;

const thought = () => ( { kind: 'thought', id: 'b' + next++, text: 'thinking' } );
const call = ( name, args ) => ( { kind: 'tool', id: 'b' + next++, name, arguments: JSON.stringify( args ), isError: false } );
const mark = ( step, status ) => call( 'update_step', { step, status } );
const answer = ( text ) => ( { kind: 'answer', id: 'b' + next++, text } );

const steps = [ 'Update src/main.cpp to use import std.', 'Update CMakeLists.txt to support C++23 modules.',
    'Reconfigure the project with CMake using Ninja.', 'Build the project using Ninja.', 'Run the executable and verify the output.' ]
    .map( ( text ) => ( { text, status: 'pending' } ) );

test( 'each step is one section holding what was done in it, and Mila\'s words stay outside', () =>
{
    // As the reply in the walk ran: step 1 marked done before its work, so the work is step 2's, as the session's plan
    // counted it.
    const blocks = [ thought(), mark( 1, 'done' ), thought(), call( 'edit_file', { path: 'src/main.cpp' } ), thought(), mark( 2, 'done' ),
        thought(), call( 'edit_file', { path: 'CMakeLists.txt' } ), thought(), mark( 3, 'done' ), thought(), mark( 4, 'in_progress' ),
        thought(), call( 'run_command', { command: 'ninja -C build' } ), answer( 'The build fails to find module std.' ) ];

    const items = planRunSections( 'e1', blocks, steps );

    assert.deepEqual( items.map( ( item ) => item.kind === 'step' ? 'step ' + item.number + ' ' + item.status : item.block.kind ),
        [ 'step 1 done', 'step 2 done', 'step 3 done', 'step 4 in_progress', 'answer' ] );
    assert.deepEqual( items[ 0 ].blocks.map( ( block ) => block.name ?? block.kind ), [ 'thought', 'update_step' ],
        'what came before the first marking was that step\'s' );

    const two = items.find( ( item ) => item.number === 2 );

    assert.equal( two.text, 'Update CMakeLists.txt to support C++23 modules.' );
    assert.deepEqual( two.blocks.map( ( block ) => block.name ?? block.kind ), [ 'thought', 'edit_file', 'thought', 'update_step' ] );
    assert.equal( items.find( ( item ) => item.number === 4 ).blocks.length, 4, 'its marking, thoughts and the build' );
    assert.equal( items.length, 5, 'fifteen blocks drawn as five lines' );
} );

test( 'a step marked closes the open steps before it, and a skipped step says so', () =>
{
    const blocks = [ mark( 1, 'in_progress' ), call( 'run_command', { command: 'a' } ), mark( 2, 'in_progress' ), mark( 3, 'skipped' ) ];
    const items = planRunSections( 'e2', blocks, steps );

    assert.deepEqual( items.map( ( item ) => [ item.number, item.status ] ), [ [ 1, 'done' ], [ 2, 'done' ], [ 3, 'skipped' ] ] );
} );

test( 'a reply that marks no step is its blocks as they are, and a step with no words is named by its number', () =>
{
    const plain = [ thought(), call( 'read_file', { path: 'a' } ), answer( 'Done.' ) ];

    assert.deepEqual( planRunSections( 'e3', plain, steps ).map( ( item ) => item.block ), plain );
    assert.equal( planRunSections( 'e4', [ mark( 7, 'in_progress' ) ], steps )[ 0 ].text, 'Step 7' );
    assert.equal( planRunSections( 'e5', [ mark( 1, 'in_progress' ) ], null )[ 0 ].text, 'Step 1' );
} );
