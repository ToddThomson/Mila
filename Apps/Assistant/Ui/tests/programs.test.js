// A project's programs, listed (AssistantProjects.md 4.6; Todd, 2026-12-07: "Let's just build it as a first try") and run
// contained once the person has granted the build (4.6.1): the session lists them, the page keeps them by the root they
// are of, and the sheet before a run warns and asks.

import { test } from 'node:test';
import assert from 'node:assert/strict';
import { createInitialState, reduce } from '../state.js';
import { createMockSession } from '../mock/session.js';
import { programGrantWords } from '../format.js';

test( 'the sheet before a program runs warns that nobody has checked it and says what it can and cannot reach', () =>
{
    const words = programGrantWords( { project: 'p', path: 'build/calc.exe', name: 'calc.exe', identity: 'abc',
        built: '2026-12-07T20:00:00Z', libraries: [ 'helper.dll' ], writes_project: true } );

    assert.equal( words.title, 'Run calc.exe?' );
    assert.match( words.warning, /nobody has checked/ );
    assert.equal( words.action, 'Run it contained' );

    const facts = Object.fromEntries( words.facts );

    assert.equal( facts.Program, 'build/calc.exe' );
    assert.equal( facts[ 'Built with' ], 'helper.dll' );
    assert.equal( facts[ 'It can' ], 'Read and change this project\'s folder' );
    assert.match( facts[ 'It cannot' ], /internet/ );
    assert.match( words.note, /built again, Mila asks again/ );

    assert.equal( Object.fromEntries( programGrantWords( { path: 'a.exe', name: 'a.exe', writes_project: false } ).facts )[ 'It can' ],
        'Read this project\'s folder' );
    assert.equal( programGrantWords( { name: 'no path' } ), null );
} );

test( 'Run asks first, and only the yes starts the program', () =>
{
    const events = [];
    const session = createMockSession( { scenario: 16, emit: ( event ) => events.push( event ), schedule: () => 0, cancel: () => {},
        now: () => Date.parse( '2026-12-07T20:00:00Z' ) } );

    session.handle( { v: 1, type: 'project.run_program', project: 'project-mock-calculator', path: 'build/calc.exe' } );

    const asked = events.find( ( event ) => event.type === 'program.grant_asked' );

    assert.ok( asked !== undefined );
    assert.equal( events.some( ( event ) => event.type === 'program.started' ), false );

    session.handle( { v: 1, type: 'project.grant_program', project: asked.project, path: asked.path, identity: asked.identity } );

    assert.ok( events.some( ( event ) => event.type === 'program.started' && event.name === 'calc.exe' ) );
} );

test( "the programs the session lists are kept by the project's root, and a malformed entry is dropped", () =>
{
    const state = reduce( createInitialState(), { type: 'project.programs_listed', project: 'p-calc',
        programs: [ { path: 'build/calc.exe', name: 'calc.exe', built: '2026-12-07T20:00:00Z' }, { name: 'no path' } ] } );

    assert.equal( state.programs.key, 'project:p-calc' );
    assert.deepEqual( state.programs.items.map( ( program ) => program.path ), [ 'build/calc.exe' ] );
    assert.equal( reduce( state, { type: 'project.programs_listed', programs: [] } ), state, 'a list of no project is not kept' );
} );

test( "the mock lists a project's built program and not a build system's own, as the session does", () =>
{
    const events = [];
    const session = createMockSession( { scenario: 16, emit: ( event ) => events.push( event ), schedule: () => 0, cancel: () => {},
        now: () => Date.parse( '2026-12-07T20:00:00Z' ) } );

    session.handle( { v: 1, type: 'project.programs', project: 'project-mock-calculator' } );

    const listed = events.find( ( event ) => event.type === 'project.programs_listed' );

    assert.ok( listed !== undefined );
    assert.deepEqual( listed.programs.map( ( program ) => program.path ), [ 'build/calc.exe' ] );
} );
