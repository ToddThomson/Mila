// Mila's window hidden from screen capture while any program with a window runs beside it, and shown again after the
// last (Apps/Assistant/AssistantWindowPrograms.md 6).

import { test } from 'node:test';
import assert from 'node:assert/strict';
import { createCaptureGuard } from '../src/capture-guard.js';

const opened = ( run ) => ( { type: 'program.window_opened', run, project: 'p', path: 'build/calc.exe', name: 'calc.exe' } );
const closed = ( run ) => ( { type: 'program.window_closed', run, project: 'p', path: 'build/calc.exe', name: 'calc.exe', exit_code: 0,
    ended: false, problem: null } );

test( 'the window is hidden as the first program opens and shown again only after the last has closed', () =>
{
    const calls = [];
    const guard = createCaptureGuard( ( hidden ) => calls.push( hidden ) );

    guard.observe( opened( 1 ) );
    guard.observe( opened( 2 ) );

    assert.deepEqual( calls, [ true ], 'hidden once, as the first opens' );
    assert.equal( guard.hidden(), true );

    guard.observe( closed( 1 ) );

    assert.deepEqual( calls, [ true ], 'still hidden while the second runs' );

    guard.observe( closed( 2 ) );

    assert.deepEqual( calls, [ true, false ] );
    assert.equal( guard.hidden(), false );
} );

test( 'a session gone shows the window again, and other messages or a close for no run change nothing', () =>
{
    const calls = [];
    const guard = createCaptureGuard( ( hidden ) => calls.push( hidden ) );

    guard.observe( closed( 9 ) );
    guard.observe( { type: 'turn.text', run: 1 } );
    guard.observe( { type: 'program.window_opened', run: 'one' } );
    guard.observe( null );

    assert.deepEqual( calls, [] );

    guard.observe( opened( 3 ) );
    guard.ended();

    assert.deepEqual( calls, [ true, false ] );

    guard.ended();

    assert.deepEqual( calls, [ true, false ], 'nothing to show again' );
} );
