// The Navigator's projects (Todd's walks 22 and 28, 2026-11-30): a project opened in this run joins the strip once, at
// its end; only the last project the person was in is kept, for a window that opens on it. Its Chat is the person's one
// conversation (AssistantMasterSession.md 4.1).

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

function sessionIn( conversationId )
{
    return { model: 'm', busy: false, streams: [ { stream_id: 's', conversation_id: conversationId } ] };
}

// Todd, 2026-12-01: "The order of the icons in the navigator: Workspace, Project, Chat. Project and Chat are only seen
// when there is one open."
test( 'the strip is the Workspace, the projects opened, then the current chat, each only while there is one', () =>
{
    const base = { place: 'workspace', projectId: null, conversationId: null, opening: null, viewing: null, session: null, transcript: [],
        projects: [ { id: 'p-a', name: 'Hello World 2' } ],
        conversations: [ { id: 'c-now', title: 'Greetings', project: null, named: true }, { id: 'c-before', title: 'Weekend', project: null, named: true } ] };
    const kinds = ( items ) => items.map( ( item ) => item.kind + ( item.current ? '*' : '' ) );

    assert.deepEqual( kinds( navigatorItems( base, [] ) ), [ 'workspace*' ], 'nothing open, the Workspace alone' );
    assert.deepEqual( kinds( navigatorItems( { ...base, session: sessionIn( null ) }, [] ) ), [ 'workspace*' ],
        'before the person writes there is no chat' );

    const talking = { ...base, session: sessionIn( 'c-now' ), conversationId: 'c-now' };
    const inChat = { ...talking, place: 'chat' };

    assert.equal( chatHere( inChat ), 'c-now' );
    assert.deepEqual( kinds( navigatorItems( inChat, [ 'p-a' ] ) ), [ 'workspace', 'project', 'chat*' ] );
    assert.equal( navigatorItems( inChat, [] ).at( -1 ).label, 'Greetings' );

    const inProject = { ...talking, place: 'project', projectId: 'p-a' };

    assert.deepEqual( kinds( navigatorItems( inProject, [ 'p-a' ] ) ), [ 'workspace', 'project*', 'chat' ],
        'the chat stays, unmarked, wherever the person goes' );
    assert.deepEqual( kinds( navigatorItems( { ...talking, projects: [] }, [ 'p-a' ] ) ), [ 'workspace*', 'chat' ],
        'a project deleted leaves the strip' );

    const reading = { ...inChat, conversationId: 'c-before', viewing: { activeId: 'c-now', held: [] } };

    assert.deepEqual( kinds( navigatorItems( reading, [] ) ), [ 'workspace', 'chat' ], 'an earlier chat being read marks nothing' );
    assert.equal( navigatorItems( reading, [] ).at( -1 ).id, 'c-now' );
} );

test( 'the last project comes back as kept, and none when storage refuses', () =>
{
    const kept = new Map( [ [ 'mila.navigator.last', 'p-b' ] ] );
    const storage = { getItem: ( key ) => kept.get( key ) ?? null, setItem: ( key, value ) => kept.set( key, value ) };
    const refusing = { getItem: () => { throw new Error( 'refused' ); }, setItem: () => { throw new Error( 'refused' ); } };

    assert.equal( readLastProject( storage ), 'p-b' );
    assert.equal( readLastProject( refusing ), null );
} );
