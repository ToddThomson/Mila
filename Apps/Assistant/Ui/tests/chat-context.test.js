// A chat has one context, a project or the Workspace (Todd, 2026-12-15: "The chat's context is either a project or the
// workspace"): it is listed only there, opens there, and a message written elsewhere begins a new chat.

import { test } from 'node:test';
import assert from 'node:assert/strict';

import { createInitialState, reduce, listedChats, projectChats, conversationShowsExchange } from '../state.js';

function apply( state, messages )
{
    for ( const message of messages )
        state = reduce( state, message );

    return state;
}

function sessionState( conversationId )
{
    return { type: 'session.state', model: 'gemma', busy: false, project: null, plan: null, folder: null, modalities: [],
        streams: [ { stream_id: 's', parent_stream_id: null, conversation_id: conversationId, busy: false } ] };
}

const whales = { id: 'c-whales', title: 'Learning about whales', project: 'p-whales', updated: '2026-12-15T15:00:00.000Z', named: true };
const weather = { id: 'c-weather', title: 'Weather', project: null, updated: '2026-12-15T14:00:00.000Z', named: true };

function whalesUnderWay()
{
    return apply( createInitialState(), [
        { type: 'conversations.list', items: [ whales, weather ] },
        { type: 'projects.list', items: [ { id: 'p-whales', name: 'Whale Studies' } ] },
        sessionState( 'c-whales' ),
        { type: 'conversation.loaded', id: 'c-whales', title: 'Learning about whales', model: 'gemma', folder: null, project: 'p-whales',
            messages: [ { role: 'user', content: 'Teach me about whales', attachments: null } ] },
        { type: 'place.open', place: 'project', project: 'p-whales' }
    ] );
}

test( 'a project\'s chat is listed in that project only, and a Workspace chat in the Workspace only', () =>
{
    const state = whalesUnderWay();

    assert.deepEqual( listedChats( state, '' ).map( ( item ) => item.id ), [ 'c-weather' ] );
    assert.deepEqual( projectChats( state, 'p-whales' ).map( ( item ) => item.id ), [ 'c-whales' ] );
} );

test( 'a project\'s past chat opens over the project, which stays in focus; a Workspace chat has the pane', () =>
{
    const viewing = reduce( apply( whalesUnderWay(), [ sessionState( 'c-new' ) ] ), { type: 'conversation.view', id: 'c-whales' } );

    assert.equal( viewing.place, 'project' );
    assert.equal( viewing.projectId, 'p-whales' );

    const loaded = reduce( viewing, { type: 'conversation.loaded', id: 'c-whales', title: 'Learning about whales', model: 'gemma',
        folder: null, project: 'p-whales', messages: [ { role: 'user', content: 'Teach me about whales', attachments: null } ],
        ended: true, view: true } );

    assert.equal( loaded.place, 'project', 'read over Whale Studies' );
    assert.equal( loaded.projectId, 'p-whales' );
    assert.ok( conversationShowsExchange( loaded ), 'risen over the project' );

    const workspace = reduce( whalesUnderWay(), { type: 'conversation.view', id: 'c-weather' } );

    assert.equal( workspace.place, 'chat' );
} );

test( 'a message written in another context than the current chat\'s begins a new chat, shown alone', () =>
{
    const state = whalesUnderWay();
    const elsewhere = reduce( reduce( state, { type: 'place.open', place: 'workspace' } ),
        { type: 'turn.send', stream_id: 's', text: 'Will it rain tomorrow?', attachment_ids: [], focus: null } );

    assert.equal( elsewhere.conversationId, null, 'not the whales chat' );
    assert.equal( elsewhere.transcript.length, 1, 'only the new message' );

    const same = reduce( state, { type: 'turn.send', stream_id: 's', text: 'And what do they eat?', attachment_ids: [], focus: 'p-whales' } );

    assert.equal( same.conversationId, 'c-whales' );
    assert.equal( same.transcript.length, 2, 'the chat goes on' );
} );

test( 'the current chat, not loaded after a reload of the page, is loaded over its project when asked for', () =>
{
    const reloaded = apply( createInitialState(), [
        { type: 'conversations.list', items: [ whales, weather ] },
        { type: 'projects.list', items: [ { id: 'p-whales', name: 'Whale Studies' } ] },
        sessionState( 'c-whales' ),
        { type: 'place.open', place: 'project', project: 'p-whales' }
    ] );

    assert.equal( reloaded.transcript.length, 0 );

    const shown = apply( reloaded, [
        { type: 'conversation.view', id: 'c-whales' },
        { type: 'conversation.loaded', id: 'c-whales', title: 'Learning about whales', model: 'gemma', folder: null, project: 'p-whales',
            messages: [ { role: 'user', content: 'Teach me about whales', attachments: null } ], ended: false, view: true }
    ] );

    assert.equal( shown.transcript.length, 1, 'the chat as stored' );
    assert.equal( shown.viewing, null, 'the current chat, not one read' );
    assert.equal( shown.place, 'project' );
    assert.equal( shown.projectId, 'p-whales' );
    assert.ok( conversationShowsExchange( shown ) );
} );
