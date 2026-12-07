// Opening a chat only shows it; writing in it makes it the active chat (AssistantInterface.md 4.7). Todd's walks,
// 2026-12-07: clicking Greetings while the frogs session waited on a plan's card showed the frogs session under
// Greetings' name; then "Either a chat can resume or cannot", and every chat can.

import { test } from 'node:test';
import assert from 'node:assert/strict';

import { createInitialState, reduce, activeChatId, shownSession, needsYou, barMode } from '../state.js';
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

// Todd, 2026-12-07: "the transitioning from Greetings is now broken!" when a message written there stayed in it.
test( 'a chat viewed can be resumed, but Greetings hands off to a new chat', () =>
{
    assert.equal( barMode( reduce( waitingOnACard(), viewedChat ) ), 'reply' );
    assert.equal( barMode( reduce( waitingOnACard(), viewedGreetings ) ), 'start' );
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

test( 'the active chat is marked in the Navigator, on its project', () =>
{
    const state = reduce( waitingOnACard(), viewedGreetings );
    const items = navigatorItems( state, [ 'p-frogs' ], 'c-greetings' );

    assert.equal( items.find( ( item ) => item.kind === 'project' ).active, true );
    assert.equal( items.find( ( item ) => item.kind === 'chat' ).active, false );
} );

test( 'the chat a reply is under way in needs nothing, though another is shown', () =>
{
    const state = reduce( waitingOnACard(), viewedGreetings );

    assert.ok( !needsYou( state ).some( ( row ) => row.item.id === 'c-frogs' ) );
} );
