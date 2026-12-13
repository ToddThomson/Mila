// A test workspace in development: one root holds the session's workspace, its new projects and the window's data,
// and a packaged build never takes one.

import { test } from 'node:test';
import assert from 'node:assert/strict';
import path from 'node:path';
import { testWorkspaceRoot, testWorkspaceFolders, sessionArguments } from '../src/test-workspace.js';
import { commandFor } from '../src/session-process.js';

test( 'the root is read in either form and made absolute', () =>
{
    assert.equal( testWorkspaceRoot( [ 'electron', '.', '--workspace', 'D:\\T' ], false, path.win32 ), 'D:\\T' );
    assert.equal( testWorkspaceRoot( [ 'electron', '.', '--workspace=/t' ], false, path.posix ), '/t' );
    assert.equal( testWorkspaceRoot( [ 'electron', '.', '--workspace', 'rel' ], false, path.posix ), path.posix.resolve( 'rel' ) );
} );

test( 'none is named, an empty one, a flag with no value, and a packaged build all mean the person\'s own', () =>
{
    assert.equal( testWorkspaceRoot( [ 'electron', '.' ], false ), null );
    assert.equal( testWorkspaceRoot( [ 'electron', '.', '--workspace=' ], false ), null );
    assert.equal( testWorkspaceRoot( [ 'electron', '.', '--workspace' ], false ), null );
    assert.equal( testWorkspaceRoot( [ 'Mila.exe', '--workspace', 'D:\\T' ], true, path.win32 ), null );
} );

test( 'the session, its projects and the window each have a folder under the root', () =>
{
    assert.deepEqual( testWorkspaceFolders( 'D:\\T', path.win32 ),
        { workspace: 'D:\\T\\Workspace', projects: 'D:\\T\\Projects', window: 'D:\\T\\Window' } );
} );

test( 'the session is started on the test workspace, and with nothing added for the person\'s own', () =>
{
    const folders = testWorkspaceFolders( '/t', path.posix );
    const given = { sessionPath: '/bin/mila-session', sessionArguments: sessionArguments( folders ), mockScript: 'm.js', scenario: null };

    assert.deepEqual( commandFor( given ).arguments, [ '--workspace', '/t/Workspace', '--projects-folder', '/t/Projects' ] );
    assert.deepEqual( commandFor( { ...given, sessionArguments: sessionArguments( null ) } ).arguments, [] );
} );

test( 'the mock session is given its scenario and none of the test workspace\'s arguments', () =>
{
    const given = { sessionPath: null, sessionArguments: [ '--workspace', '/t/Workspace' ], mockScript: 'm.js', scenario: '23' };

    assert.deepEqual( commandFor( given ).arguments, [ 'm.js', '--scenario', '23' ] );
} );
