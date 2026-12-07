// A project's programs, listed for the person to run (AssistantProjects.md 4.6; Todd, 2026-12-07: "Let's just build it
// as a first try"): the session lists them, the page keeps them by the root they are of, and Run asks the session.

import { test } from 'node:test';
import assert from 'node:assert/strict';
import { createInitialState, reduce } from '../state.js';
import { createMockSession } from '../mock/session.js';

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
