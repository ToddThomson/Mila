// A project's programs, listed (AssistantProjects.md 4.6; Todd, 2026-12-07: "Let's just build it as a first try") and run
// contained once the person has granted the build (4.6.1): the session lists them, the page keeps them by the root they
// are of, and the sheet before a run warns and asks. A program with a window runs beside Mila, its sheet saying what
// that lets it do, and ends from its row (Apps/AssistantWindowPrograms.md 5).

import { test } from 'node:test';
import assert from 'node:assert/strict';
import { createInitialState, reduce, windowRunOf } from '../state.js';
import { createMockSession } from '../mock/session.js';
import { programGrantWords, approvalWords } from '../format.js';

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

// Todd, 2026-12-16: the grant per build names the two openings, reading the screen and drawing over other windows.
test( 'the sheet before a program with a window runs says it runs beside Mila, sees the screen and changes no folder', () =>
{
    const words = programGrantWords( { project: 'p', path: 'build/calc.exe', name: 'calc.exe', identity: 'abc', libraries: [],
        writes_project: false, window: true } );

    assert.equal( words.title, 'Run calc.exe beside Mila?' );
    assert.match( words.warning, /nobody has checked/ );
    assert.match( words.warning, /see what's on your screen/ );
    assert.match( words.warning, /don't type a password/ );
    assert.equal( words.action, 'Run beside Mila' );

    const facts = Object.fromEntries( words.facts );

    assert.equal( facts[ 'It can' ], 'Read this project\'s folder, see your screen and draw over other windows' );
    assert.match( facts[ 'It cannot' ], /clipboard/ );
    assert.match( facts[ 'It cannot' ], /change any folder/ );
    assert.match( words.note, /hides its own window/ );

    const console = programGrantWords( { path: 'build/tool.exe', name: 'tool.exe', writes_project: true, window: false } );

    assert.equal( console.title, 'Run tool.exe?' );
    assert.equal( console.action, 'Run it contained' );
    assert.doesNotMatch( console.warning, /screen/ );
} );

test( 'a chat\'s run_program is asked about with the program\'s path and what it can see', () =>
{
    const words = approvalWords( { name: 'run_program', arguments: JSON.stringify( { path: 'build/calc.exe' } ) } );

    assert.equal( words.question, 'Run this program beside Mila?' );
    assert.deepEqual( words.facts, [ [ 'Program', 'build/calc.exe' ] ] );
    assert.match( words.notes.join( ' ' ), /see your screen/ );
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

    assert.ok( events.some( ( event ) => event.type === 'program.window_opened' && event.name === 'calc.exe' ) );
} );

test( 'a program running beside Mila is kept while it runs and shows End on its row until it closes', () =>
{
    const events = [];
    const session = createMockSession( { scenario: 16, emit: ( event ) => events.push( event ), schedule: () => 0, cancel: () => {},
        now: () => Date.parse( '2026-12-07T20:00:00Z' ) } );

    session.handle( { v: 1, type: 'project.run_program', project: 'project-mock-calculator', path: 'build/calc.exe' } );

    const asked = events.find( ( event ) => event.type === 'program.grant_asked' );

    assert.equal( asked.window, true );
    assert.equal( asked.writes_project, false );

    session.handle( { v: 1, type: 'project.grant_program', project: asked.project, path: asked.path, identity: asked.identity } );

    const opened = events.find( ( event ) => event.type === 'program.window_opened' );
    let state = reduce( createInitialState(), opened );

    assert.equal( windowRunOf( state, 'project:project-mock-calculator', 'build/calc.exe' )?.run, opened.run );
    assert.equal( windowRunOf( state, 'project:project-mock-calculator', 'build/other.exe' ), undefined, 'another program shows no End' );
    assert.equal( windowRunOf( state, 'project:other', 'build/calc.exe' ), undefined, 'nor the same path in another project' );

    session.handle( { v: 1, type: 'program.end', run: opened.run + 1 } );

    assert.equal( events.some( ( event ) => event.type === 'program.window_closed' ), false, 'End reaches only its own run' );

    session.handle( { v: 1, type: 'program.end', run: opened.run } );

    const closed = events.find( ( event ) => event.type === 'program.window_closed' );

    assert.equal( closed.ended, true );
    state = reduce( state, closed );
    assert.equal( windowRunOf( state, 'project:project-mock-calculator', 'build/calc.exe' ), undefined );
    assert.deepEqual( state.windowRuns, [] );
} );

test( 'a malformed opening is not kept, and a close for no run changes nothing', () =>
{
    const state = createInitialState();

    assert.equal( reduce( state, { type: 'program.window_opened', run: 'one', name: 'calc.exe' } ), state );
    assert.equal( reduce( state, { type: 'program.window_closed', run: 4 } ), state );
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
