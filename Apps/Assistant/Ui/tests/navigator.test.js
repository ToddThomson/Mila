// The Navigator (Todd's walks 22 and 28, 2026-11-30): the Workspace and the project in focus, and nothing else (Todd,
// 2026-12-15: "Only the current project in focus needs to be shown"); the last project in focus is kept, for a window
// that starts on it. The conversation is no place
// of its own, so the strip has no Chat (Todd, 2026-12-15).

import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readLastProject, navigatorItems } from '../views/navigator.js';

function sessionIn( conversationId )
{
    return { model: 'm', busy: false, streams: [ { stream_id: 's', conversation_id: conversationId } ] };
}

// Todd, 2026-12-01: "The order of the icons in the navigator: Workspace, Project, Chat"; 2026-12-15: the Chat went, as
// both a chat and the project were marked.
test( 'the strip is the Workspace and the project in focus, marked, and never a chat', () =>
{
    const base = { place: 'workspace', projectId: null, conversationId: null, opening: null, viewing: null, session: null, transcript: [],
        projects: [ { id: 'p-a', name: 'Hello World 2' } ],
        conversations: [ { id: 'c-now', title: 'Greetings', project: null, named: true }, { id: 'c-before', title: 'Weekend', project: null, named: true } ] };
    const kinds = ( items ) => items.map( ( item ) => item.kind + ( item.current ? '*' : '' ) );

    assert.deepEqual( kinds( navigatorItems( base ) ), [ 'workspace*' ], 'nothing open, the Workspace alone' );
    assert.deepEqual( kinds( navigatorItems( { ...base, session: sessionIn( null ) } ) ), [ 'workspace*' ],
        'before the person writes there is no chat' );

    const talking = { ...base, session: sessionIn( 'c-now' ), conversationId: 'c-now', transcript: [ { kind: 'user' } ] };
    const inChat = { ...talking, place: 'chat' };

    assert.deepEqual( kinds( navigatorItems( inChat ) ), [ 'workspace*' ], 'a chat read is in the Workspace' );

    const inProject = { ...talking, place: 'project', projectId: 'p-a', raised: true, barOwned: true };

    assert.deepEqual( kinds( navigatorItems( inProject ) ), [ 'workspace', 'project*' ],
        'the conversation risen over the project marks only the project' );
    assert.deepEqual( kinds( navigatorItems( { ...inProject, projects: [] } ) ), [ 'workspace*' ],
        'a project deleted leaves the strip' );
} );

// Todd, 2026-12-16: "The Nav bar needs to show the Project icon which directs to the project explorer when clicked (for an
// active project)".
test( 'the project Mila\'s active chat is in stays on the strip when the person leaves it', () =>
{
    const projects = [ { id: 'p-ants', name: 'Ants' }, { id: 'p-whales', name: 'Whales' } ];
    const conversations = [ { id: 'c-ants', title: 'Ant Explorer Fix 2', project: 'p-ants', named: true } ];
    const session = { model: 'm', busy: false, streams: [ { stream_id: 's', conversation_id: 'c-ants' } ] };
    const base = { place: 'workspace', projectId: null, conversationId: 'c-ants', opening: null, viewing: null, session, transcript: [],
        projects, conversations };
    const shown = ( items ) => items.map( ( item ) => ( item.id ?? item.kind ) + ( item.current ? '*' : '' ) + ( item.active ? '+' : '' ) );

    assert.deepEqual( shown( navigatorItems( base ) ), [ 'workspace*', 'p-ants+' ], 'in the Workspace, the active project is one click away' );
    assert.deepEqual( shown( navigatorItems( { ...base, place: 'project', projectId: 'p-ants' } ) ), [ 'workspace', 'p-ants*+' ],
        'in focus and active, it is there once' );
    assert.deepEqual( shown( navigatorItems( { ...base, place: 'project', projectId: 'p-whales' } ) ), [ 'workspace', 'p-whales*', 'p-ants+' ],
        'another project in focus, the active one after it' );
    assert.deepEqual( shown( navigatorItems( { ...base, conversations: [ { ...conversations[ 0 ], project: null } ] } ) ), [ 'workspace*' ],
        'a Workspace chat adds no project' );
} );

test( 'the last project comes back as kept, and none when storage refuses', () =>
{
    const kept = new Map( [ [ 'mila.navigator.last', 'p-b' ] ] );
    const storage = { getItem: ( key ) => kept.get( key ) ?? null, setItem: ( key, value ) => kept.set( key, value ) };
    const refusing = { getItem: () => { throw new Error( 'refused' ); }, setItem: () => { throw new Error( 'refused' ); } };

    assert.equal( readLastProject( storage ), 'p-b' );
    assert.equal( readLastProject( refusing ), null );
} );
