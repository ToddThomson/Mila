// An earlier chat opens only to be read; what the person writes goes on in the current chat (AssistantMasterSession.md 7).
// Todd's walk, 2026-12-07: clicking Greetings while the frogs session waited on a plan's card showed the frogs session
// under Greetings' name.

import { test } from 'node:test';
import assert from 'node:assert/strict';

import { createInitialState, reduce, activeChatId, shownSession, needsYou, barMode, listedChats } from '../state.js';
import { navigatorItems } from '../views/navigator.js';

function apply( state, messages )
{
    for ( const message of messages )
        state = reduce( state, message );

    return state;
}

function sessionState( conversationId, busy, extra )
{
    return { type: 'session.state', model: 'gemma', busy, project: 'p-frogs', plan: null, folder: null,
        modalities: [], streams: [ { stream_id: 's', parent_stream_id: null, conversation_id: conversationId, busy } ], ...extra };
}

const greetings = { id: 'c-greetings', title: 'Greetings', project: null, ended: '2026-12-07T17:37:03.000Z', updated: '2026-12-07T17:37:03.000Z',
    named: true };
const frogs = { id: 'c-frogs', title: 'Learning about frogs', project: 'p-frogs', updated: '2026-12-07T17:48:40.000Z', named: true };

/** The frogs session open and active, its reply waiting on a card. */
function waitingOnACard()
{
    return apply( createInitialState(), [
        { type: 'conversations.list', items: [ greetings, frogs ] },
        { type: 'projects.list', items: [ { id: 'p-frogs', name: 'Frogs' } ] },
        sessionState( 'c-frogs', false ),
        { type: 'conversation.loaded', id: 'c-frogs', title: 'Learning about frogs', model: 'gemma', folder: null, project: 'p-frogs',
            messages: [ { role: 'user', content: 'I would like to learn everything about frogs', attachments: null } ] },
        sessionState( 'c-frogs', true ),
        { type: 'turn.begin', turn_id: 't2', conversation_id: 'c-frogs' },
        { type: 'turn.tool_call', turn_id: 't2', round: 1, call_id: 'call-5', name: 'web_search', summary: 'Searching the web for frogs',
            arguments: '{"query":"frogs"}' },
        { type: 'turn.tool_approval', turn_id: 't2', call_id: 'call-5', choices: [ 'allow_once', 'deny' ] }
    ] );
}

const viewedGreetings = { type: 'conversation.loaded', id: 'c-greetings', title: 'Greetings', model: 'gemma', folder: null, project: null,
    messages: [ { role: 'assistant', content: 'Hello, I am Mila.', thought: null, tool_calls: null, stats: null } ], ended: true, view: true };

const viewedChat = { type: 'conversation.loaded', id: 'c-kv', title: 'KV cache', model: 'gemma', folder: null, project: null,
    messages: [ { role: 'user', content: 'Why does a KV cache help?', attachments: null } ], ended: false, view: true };

test( 'a chat opened while a card waits is shown, and the active chat keeps its reply', () =>
{
    const state = reduce( waitingOnACard(), viewedGreetings );

    assert.equal( state.conversationId, 'c-greetings' );
    assert.equal( state.transcript.length, 1 );
    assert.equal( state.transcript[ 0 ].blocks[ 0 ].text, 'Hello, I am Mila.' );
    assert.equal( activeChatId( state ), 'c-frogs' );
    assert.equal( state.viewing.held.length, 2 );
    assert.equal( shownSession( state ).project, null );
} );

// What the bar does before it sends from a chat being read: back to the current chat, where the message goes on.
test( 'writing in an earlier chat goes on in the current chat, from Greetings too', () =>
{
    for ( const viewed of [ viewedChat, viewedGreetings ] )
    {
        const back = reduce( reduce( waitingOnACard(), viewed ), { type: 'conversation.return' } );

        assert.equal( back.conversationId, 'c-frogs' );
        assert.notEqual( barMode( back ), 'start', 'the message goes on in it' );

        // The frogs chat is kept in Frogs, so it is back over Frogs (Todd, 2026-12-15).
        assert.equal( back.place, 'project' );
        assert.equal( back.projectId, 'p-frogs' );
    }
} );

test( 'a reply goes on in the active chat while another is shown, and coming back shows it as it stands', () =>
{
    let state = reduce( waitingOnACard(), viewedGreetings );

    state = apply( state, [
        { type: 'turn.tool_decision', turn_id: 't2', call_id: 'call-5', decision: 'allow_once' },
        { type: 'turn.tool_result', turn_id: 't2', call_id: 'call-5', result: 'Frogs are amphibians.', is_error: false },
        { type: 'turn.text', turn_id: 't2', round: 2, channel: 'answer', text: 'Frogs are amphibians.' },
        sessionState( 'c-frogs', true )
    ] );

    assert.equal( state.conversationId, 'c-greetings', 'the session state does not take the shown chat away' );
    assert.equal( state.transcript.length, 1, 'nothing of the reply is written into the shown chat' );

    state = reduce( state, { type: 'conversation.return' } );

    const reply = state.transcript[ 1 ];

    assert.equal( state.conversationId, 'c-frogs' );
    assert.equal( state.viewing, null );
    assert.ok( reply.blocks.some( ( block ) => block.kind === 'answer' && block.text === 'Frogs are amphibians.' ) );
} );

test( 'with no reply under way, opening a chat still only shows it; the active chat changes when the session opens one', () =>
{
    let state = apply( createInitialState(), [
        { type: 'conversations.list', items: [ greetings, frogs ] },
        sessionState( null, false, { project: null } ),
        { type: 'conversation.view', id: 'c-greetings' },
        viewedGreetings,
        sessionState( null, false, { project: null } )
    ] );

    assert.equal( state.conversationId, 'c-greetings' );
    assert.equal( activeChatId( state ), null, 'after a restart no chat is active until the person writes' );
    assert.notEqual( state.viewing, null );

    state = apply( state, [
        { ...viewedGreetings, view: undefined },
        sessionState( 'c-greetings', false, { project: null } )
    ] );

    assert.equal( state.viewing, null );
    assert.equal( activeChatId( state ), 'c-greetings' );
} );

// Todd, 2026-12-15: the Navigator has no Chat; the conversation rises over the place in focus.
test( 'the Navigator never shows a chat, read or current', () =>
{
    const reading = reduce( waitingOnACard(), viewedGreetings );
    const chats = ( state ) => navigatorItems( state ).filter( ( item ) => item.kind === 'chat' );

    assert.deepEqual( chats( reading ), [] );
    assert.deepEqual( chats( reduce( reading, { type: 'conversation.return' } ) ), [] );
} );

test( 'the chat a reply is under way in needs nothing, though another is shown', () =>
{
    const state = reduce( waitingOnACard(), viewedGreetings );

    assert.ok( !needsYou( state ).some( ( row ) => row.item.id === 'c-frogs' ) );
} );

// AssistantMasterSession.md 7: *Chats* lists the current chat first, then the earlier ones, newest first.
test( 'Chats lists the current chat first, then the earlier ones newest first', () =>
{
    const older = { id: 'c-older', title: 'Older', project: null, updated: '2026-12-01T10:00:00.000Z', named: true };
    const newer = { id: 'c-newer', title: 'Newer', project: null, updated: '2026-12-09T10:00:00.000Z', named: true };
    const current = { id: 'c-now', title: 'Now', project: null, updated: '2026-12-05T10:00:00.000Z', named: true };
    const state = apply( createInitialState(), [ { type: 'conversations.list', items: [ older, newer, current ] },
        sessionState( 'c-now', false, { project: null } ) ] );

    assert.deepEqual( listedChats( state, '' ).map( ( item ) => item.id ), [ 'c-now', 'c-newer', 'c-older' ] );
    assert.deepEqual( listedChats( state, 'old' ).map( ( item ) => item.id ), [ 'c-older' ] );
} );
