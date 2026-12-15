// The onboarding's panes are gone through once (AssistantOnboarding.md 4.4): a first run shows them from the welcome,
// and a launch part way through the interview shows Almost Ready while Mila gets ready, then the interview's chat.
// Each plays the mock's scenario through the page's own reducer.

import { test } from 'node:test';
import assert from 'node:assert/strict';

import { createMockSession } from '../mock/session.js';
import { createInitialState, reduce, setupPane, needsYou, barMode, emptyScreen } from '../state.js';
import { attentionLine } from '../format.js';
import { createClock } from './clock.js';

const start = Date.UTC( 2026, 10, 25, 15, 0, 0 );

/** The scenario through the page: every event reduced as the window's page reduces it, and each pane it showed. */
function play( scenario )
{
    const clock = createClock( start );
    const played = { state: createInitialState(), panes: [], events: [] };
    const emit = ( message ) =>
    {
        played.events.push( message );
        played.state = reduce( played.state, message );
        played.panes.push( setupPane( played.state ) );
    };
    const session = createMockSession( { scenario, emit, schedule: clock.schedule, cancel: clock.cancel, now: clock.now } );

    session.handle( { v: 1, type: 'ready' } );

    return { clock, session, played };
}

function aFirstRunBeginsAtTheWelcome()
{
    const { played } = play( 21 );

    assert.equal( setupPane( played.state ), 'welcome' );
}

test( 'a first run begins at the welcome', aFirstRunBeginsAtTheWelcome );

// Todd's walk, 2026-12-01: quit at Greetings before answering and launched again, "it showed the last part of the
// onboarding"; then "What should Mila open with when not started with a specific chat or project. I think it should be
// the Workspace". The chat waits under Needs you, and goes on where it was when opened.
function aLaunchPartWayThroughTheInterviewOpensTheWorkspaceWithItsChatWaiting()
{
    const { clock, session, played } = play( 22 );
    const screens = [ emptyScreen( played.state ) ];

    clock.run( () =>
    {
        screens.push( emptyScreen( played.state ) );

        return played.state.session.model !== null && played.state.session.busy === false;
    } );

    assert.equal( screens.some( ( screen ) => screen === 'choose-model' || screen === 'first-run' ), false, 'no model is asked for while the setup\'s loads' );
    assert.deepEqual( played.panes.filter( ( pane ) => pane !== null ), [], 'no setup pane is shown' );
    assert.equal( played.events.some( ( event ) => event.type === 'interview' ), false, 'the chat is not opened' );
    assert.equal( played.state.place, 'workspace' );

    const waiting = needsYou( played.state ).find( ( row ) => row.item.id === played.state.session.setup_conversation );
    assert.ok( waiting !== undefined, 'the unfinished setup is under Needs you' );
    assert.equal( attentionLine( waiting ), 'Still to do: what to call you' );

    const open = { type: 'conversation.open', id: played.state.session.setup_conversation };
    played.state = reduce( played.state, open );
    session.handle( { v: 1, ...open } );

    assert.match( played.state.transcript.find( ( entry ) => entry.kind === 'assistant' ).answer, /what should I call you\?$/ );

    session.handle( { v: 1, type: 'turn.send', stream_id: 'stream-1', text: 'Alex', attachment_ids: [] } );
    clock.run( () => played.events.some( ( event ) => event.type === 'turn.end' ) );

    assert.equal( played.state.conversationId, played.state.session.setup_conversation, 'the answer goes on in the same chat' );
    assert.match( played.state.transcript.filter( ( entry ) => entry.kind === 'assistant' ).pop().answer, /nice to meet you, Alex/ );
}

// An earlier chat opens only to be read (AssistantMasterSession.md 7), the setup's included, so an interview left part way
// cannot be taken up again; how it goes on in the one conversation is Todd's to decide (Issues/Untriaged.md).
test( 'a launch part way through the interview opens the Workspace, its chat waiting',
    { skip: 'an unfinished setup chat opens read-only in the one conversation: undecided' },
    aLaunchPartWayThroughTheInterviewOpensTheWorkspaceWithItsChatWaiting );

/** Scenario 21 through its panes to the interview's first question: the terms, the download, the panes' end. */
function toTheInterview()
{
    const played = play( 21 );
    const { clock, session } = played;
    const license = played.played.events.filter( ( event ) => event.type === 'license' ).pop();

    session.handle( { v: 1, type: 'license.accept', sha256: license.sha256 } );
    session.handle( { v: 1, type: 'onboarding.download' } );
    session.handle( { v: 1, type: 'onboarding.panes_done' } );
    clock.run( () => played.played.events.some( ( event ) => event.type === 'interview' ) );
    clock.run( () => played.played.state.session.busy === false );

    return played;
}

// Reading the features while the model loads, then Continue: the features stay until the interview's chat opens, with
// no Getting Mila Ready between (Todd's walk, 2026-11-30: "the last onboarding screen just flashes").
function aPersonWhoFinishesAfterMilaIsReadyGoesStraightToTheChat()
{
    const { clock, session, played } = play( 21 );
    const license = played.events.filter( ( event ) => event.type === 'license' ).pop();
    const page = ( message ) =>
    {
        played.state = reduce( played.state, message );
        played.panes.push( setupPane( played.state ) );
        session.handle( { v: 1, ...message } );
    };

    page( { type: 'license.accept', sha256: license.sha256 } );
    page( { type: 'onboarding.download' } );
    clock.run( () => played.state.session.model !== null );

    const before = played.panes.length;

    page( { type: 'onboarding.panes_done' } );
    clock.run( () => played.events.some( ( event ) => event.type === 'interview' ) );

    const after = played.panes.slice( before ).filter( ( pane ) => pane !== null );

    assert.equal( after.includes( 'getting-ready' ), false, 'Getting Mila Ready flashed: ' + after.join( ', ' ) );
    assert.equal( setupPane( played.state ), null, 'the setup has ended' );
}

test( 'a person who finishes the panes after Mila is ready goes straight to the chat', aPersonWhoFinishesAfterMilaIsReadyGoesStraightToTheChat );

/** The person's message, and the reply played to its end. */
function say( played, text )
{
    const ended = played.played.events.filter( ( event ) => event.type === 'turn.end' ).length;

    played.session.handle( { v: 1, type: 'turn.send', stream_id: 'stream-1', text, attachment_ids: [] } );
    played.clock.run( () => played.played.events.filter( ( event ) => event.type === 'turn.end' ).length > ended );
}

/** What the setup has still to accomplish, as the workspace reads its chat; null for a chat that is not the setup's. */
function stillToDo( state )
{
    const item = state.conversations.find( ( conversation ) => conversation.id === state.session.setup_conversation );

    return item === undefined ? null : item.setup;
}

function anUnfinishedSetupNeedsThePersonWithWhatIsStillToDoAndShowsNoPlan()
{
    const played = toTheInterview();
    const asked = played.played.state;

    // The greeting asks only the name (AssistantPersonRecord.md 6).
    assert.deepEqual( stillToDo( asked ), [ 'What to call you' ] );
    assert.equal( asked.session.plan, null, 'the setup is not a plan, and none is drawn' );

    const waiting = needsYou( asked ).find( ( row ) => row.item.id === asked.session.setup_conversation );
    assert.ok( waiting !== undefined, 'the unfinished setup is under Needs you' );
    assert.equal( waiting.kind, 'setup' );
    assert.equal( attentionLine( waiting ), 'Still to do: what to call you' );
}

test( 'an unfinished setup needs the person, with what is still to do, and shows no plan', anUnfinishedSetupNeedsThePersonWithWhatIsStillToDoAndShowsNoPlan );

// Round 13: the setup downloads one model, the interview runs on it, and nothing more is asked or downloaded. Since
// 2026-11-29 the chat the setup ran in ends with it, and the person's next message starts their first chat of their own.
function onceTheNameIsAnsweredTheSetupEndsAndItsChatEnds()
{
    const played = toTheInterview();

    say( played, 'Alex' );

    const { state } = played.played;

    assert.equal( played.played.events.some( ( event ) => event.type === 'turn.offer' ), false, 'nothing is asked' );
    assert.equal( played.played.events.some( ( event ) => event.type === 'turn.answered' ), false, 'the app adds no line of its own' );
    assert.equal( state.session.onboarding, 'done' );
    assert.deepEqual( stillToDo( state ), [] );
    assert.equal( needsYou( state ).some( ( row ) => row.item.id === state.session.setup_conversation ), false, 'and needs nothing more' );

    const last = state.transcript.filter( ( entry ) => entry.kind === 'assistant' ).pop();
    // Greetings is for the introductions alone, so its last reply asks nothing a chat that takes no more messages would
    // have to answer (Todd's walk, 2026-12-06).
    assert.doesNotMatch( last.answer, /\?$/, 'the introductions end without a question' );
    assert.match( last.answer, /When you're ready, let's start a new chat: just ask me anything\.$/ );

    // The setup's chat has ended: it is kept under its own name, and the bar there starts a new chat. Every other chat
    // can be resumed; this one hands off (Todd, 2026-12-07: "the transitioning from Greetings is now broken!", when a
    // message written there after the setup stayed in it).
    assert.equal( state.session.ended, true );
    assert.equal( barMode( { ...state, place: 'chat' } ), 'start' );

    const errors = played.played.events.filter( ( event ) => event.type === 'error' ).length;
    say( played, 'Help me plan a weekend away' );

    const after = played.played.state;
    assert.equal( played.played.events.filter( ( event ) => event.type === 'error' ).length, errors );
    assert.notEqual( after.conversationId, state.session.setup_conversation, 'the next message is a chat of its own' );
    assert.equal( after.session.ended, false );

    const setup = after.conversations.find( ( conversation ) => conversation.id === state.session.setup_conversation );
    const first = after.conversations.find( ( conversation ) => conversation.id === after.conversationId );
    assert.equal( setup.title, 'Greetings' );
    assert.equal( typeof setup.ended, 'string' );
    assert.equal( setup.messages === undefined || !setup.messages.some( ( message ) => message.content === 'Help me plan a weekend away' ), true );
    assert.equal( first.title, 'New chat', 'named by Mila or the person, never by its first line' );
}

test( 'once the name is answered, the setup ends and its chat hands off to a new one', onceTheNameIsAnsweredTheSetupEndsAndItsChatEnds );
