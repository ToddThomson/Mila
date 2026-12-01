// The Navigator's projects (Todd's walks 22 and 28, 2026-11-30): a project opened in this run joins the strip once, at
// its end; only the last project the person was in is kept, for a window that opens on it.

import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readLastProject, withProject, navigatorItems, chatHere } from '../views/navigator.js';

test( 'a project opened joins the strip at its end, once', () =>
{
    const opened = [ 'p-a' ];

    assert.deepEqual( withProject( opened, 'p-b' ), [ 'p-a', 'p-b' ] );
    assert.equal( withProject( opened, 'p-a' ), opened, 'already there, the strip is unchanged' );
    assert.equal( withProject( opened, null ), opened, 'outside a project nothing joins' );
} );

// Todd, 2026-12-01: "The order of the icons in the navigator: Workspace, Project, Chat. Project and Chat are only seen
// when there is one open. Remember a Chat is an un-homed session."
test( 'the strip is the Workspace, the projects opened, then the chat in no project, each only while there is one', () =>
{
    const base = { place: 'workspace', projectId: null, conversationId: null, session: null, transcript: [],
        projects: [ { id: 'p-a', name: 'Hello World 2' } ],
        conversations: [ { id: 'c-loose', title: 'Greetings', project: null }, { id: 'c-in', title: 'Build it', project: 'p-a' } ] };
    const kinds = ( items ) => items.map( ( item ) => item.kind + ( item.current ? '*' : '' ) );

    assert.deepEqual( kinds( navigatorItems( base, [], null ) ), [ 'workspace*' ], 'nothing open, the Workspace alone' );

    const inChat = { ...base, place: 'chat', conversationId: 'c-loose' };

    assert.equal( chatHere( inChat ), 'c-loose' );
    assert.deepEqual( kinds( navigatorItems( inChat, [ 'p-a' ], 'c-loose' ) ), [ 'workspace', 'project', 'chat*' ] );
    assert.equal( navigatorItems( inChat, [], 'c-loose' ).at( -1 ).label, 'Greetings' );

    const inProject = { ...base, place: 'project', projectId: 'p-a' };

    assert.equal( chatHere( inProject ), null );
    assert.deepEqual( kinds( navigatorItems( inProject, [ 'p-a' ], 'c-loose' ) ), [ 'workspace', 'project*', 'chat' ],
        'the chat stays, unmarked, until closed' );
    assert.deepEqual( kinds( navigatorItems( base, [ 'p-gone' ], 'c-in' ) ), [ 'workspace*' ],
        'a project deleted, and a chat moved into a project, leave the strip' );

    // Seen in the window the same day: the chat being left took the strip's Chat while the next one loaded.
    const leaving = { ...inChat, opening: 'c-in' };

    assert.equal( chatHere( leaving ), null, 'the project\'s chat being opened is no chat in no project' );
    assert.deepEqual( kinds( navigatorItems( leaving, [ 'p-a' ], null ) ), [ 'workspace', 'project*' ] );
    assert.equal( chatHere( { ...base, place: 'chat', conversationId: 'c-in', opening: 'c-loose' } ), 'c-loose' );
} );

test( 'the last project comes back as kept, and none when storage refuses', () =>
{
    const kept = new Map( [ [ 'mila.navigator.last', 'p-b' ] ] );
    const storage = { getItem: ( key ) => kept.get( key ) ?? null, setItem: ( key, value ) => kept.set( key, value ) };
    const refusing = { getItem: () => { throw new Error( 'refused' ); }, setItem: () => { throw new Error( 'refused' ); } };

    assert.equal( readLastProject( storage ), 'p-b' );
    assert.equal( readLastProject( refusing ), null );
} );
