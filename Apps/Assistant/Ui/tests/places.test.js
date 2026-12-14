// Going somewhere by asking (AssistantInterface.md 5.2): the pane follows turn.went as a click would take it, the call
// keeps the line saying where Mila went, a chat opens once the reply ends, several places in an exposed chat are the
// person's to choose, and the mock's scenario 18 answers as the session would.

import { test } from 'node:test';
import assert from 'node:assert/strict';

import { createInitialState, reduce, barMode, conversationShowsExchange, otherChat, pageForMessage } from '../state.js';
import { createMockSession } from '../mock/session.js';
import { createClock } from './clock.js';

const now = Date.UTC( 2026, 10, 20, 15, 0, 0 );

function apply( messages, state = createInitialState() )
{
    for ( const message of messages )
        state = reduce( state, message );

    return state;
}

const project = { v: 1, id: 'p-calc', name: 'Calculator app', purpose: '', instructions: '', folders: [],
    created: '2026-11-10T10:00:00.000Z', updated: '2026-11-10T10:00:00.000Z' };

/** A turn under way from the bar over the workspace, with one open_place call announced. */
function turnWithACall( place = 'workspace' )
{
    return apply( [
        { type: 'projects.list', items: [ project ] },
        { type: 'session.state', model: 'm', busy: true, streams: [ { stream_id: 'stream-1', conversation_id: 'c-bar' } ] },
        { type: 'place.open', place },
        { type: 'turn.send', stream_id: 'stream-1', text: 'Open the calculator project', attachment_ids: [] },
        { type: 'turn.begin', stream_id: 'stream-1', turn_id: 'turn-1', conversation_id: 'c-bar' },
        { type: 'turn.tool_call', stream_id: 'stream-1', turn_id: 'turn-1', round: 1, call_id: 'call-1', name: 'open_place',
            summary: 'Going to calculator', arguments: '{"place":"calculator"}' } ] );
}

function toolBlock( state )
{
    return state.transcript.find( ( entry ) => entry.kind === 'assistant' ).blocks.find( ( block ) => block.kind === 'tool' );
}

function thePaneGoesToTheProjectMilaOpenedAndTheCallSaysSo()
{
    const state = reduce( turnWithACall(), { type: 'turn.went', stream_id: 'stream-1', turn_id: 'turn-1', call_id: 'call-1',
        place: { view: 'project', id: 'p-calc' }, text: 'Opened Calculator app' } );

    assert.equal( state.place, 'project' );
    assert.equal( state.projectId, 'p-calc' );
    assert.equal( conversationShowsExchange( state ), true, 'the conversation went with the person' );
    assert.deepEqual( toolBlock( state ).went, { place: { view: 'project', id: 'p-calc' }, text: 'Opened Calculator app' } );
}

test( 'the pane goes to the project Mila opened, the conversation with it, and the call says where it went', thePaneGoesToTheProjectMilaOpenedAndTheCallSaysSo );

function aViewMilaOpenedIsOpenedAndAnUnknownOneIsNot()
{
    const went = ( view ) => reduce( turnWithACall(), { type: 'turn.went', stream_id: 'stream-1', turn_id: 'turn-1',
        call_id: 'call-1', place: { view, id: null }, text: 'Opened' } );

    assert.equal( went( 'projects' ).place, 'projects' );
    assert.equal( went( 'activity' ).place, 'activity' );
    assert.equal( went( 'reach' ).place, 'reach' );
    assert.equal( went( 'settings' ).place, 'workspace' );
}

test( 'a view Mila opened is opened, and one the page does not have is not', aViewMilaOpenedIsOpenedAndAnUnknownOneIsNot );

function theBarGoesOnWithTheConversationInTheProjectItOpened()
{
    const went = apply( [
        { type: 'turn.went', stream_id: 'stream-1', turn_id: 'turn-1', call_id: 'call-1', place: { view: 'project', id: 'p-calc' },
            text: 'Opened Calculator app' },
        { type: 'session.state', model: 'm', busy: false, project: null, streams: [ { stream_id: 'stream-1', conversation_id: 'c-bar' } ] } ],
        turnWithACall() );

    // A request -- the exchange that only opened the project -- left no chat to go on with, so the next message begins a
    // session in the project Mila opened (Todd's review, 2026-12-10; AssistantWorkspaceNodes.md 5.3).
    assert.equal( barMode( went ), 'start', 'the next question begins a session in the project Mila opened' );

    // A kept chat goes on where Mila took the person from it.
    const kept = apply( [ { type: 'conversations.list', items: [ { id: 'c-bar', title: 'Planning', project: null, named: true } ] } ], went );

    assert.equal( barMode( kept ), 'continue' );
    assert.equal( conversationShowsExchange( kept ), true );

    // A project the person opens themselves is not a switch (Todd, 2026-12-13): its page shows, the chat is named beside
    // the input, and writing there begins the project's own.
    const other = { ...project, id: 'p-other', name: 'Other' };
    const clicked = apply( [ { type: 'projects.list', items: [ project, other ] }, { type: 'place.open', place: 'project', project: 'p-other' } ], kept );

    assert.equal( conversationShowsExchange( clicked ), false );
    assert.equal( barMode( clicked ), 'start' );
    assert.deepEqual( otherChat( clicked ), { id: 'c-bar', title: 'Planning', where: 'Workspace', project: null, status: null } );
    assert.equal( reduce( went, { type: 'conversation.new' } ).wentTo, null );
}

test( 'after a request a project Mila opened begins its own session; a kept chat goes where Mila took it, not where the person goes', theBarGoesOnWithTheConversationInTheProjectItOpened );

function aReplyThatTookThePersonSomewhereGoesOnThere()
{
    const state = reduce( turnWithACall(), { type: 'turn.went', stream_id: 'stream-1', turn_id: 'turn-1',
        call_id: 'call-1', place: { view: 'projects', id: null }, text: 'Opened All projects' } );

    assert.equal( state.place, 'projects' );
    assert.equal( conversationShowsExchange( state ), true, 'the reply goes on where it took the person' );
}

test( 'a reply that took the person somewhere goes on there', aReplyThatTookThePersonSomewhereGoesOnThere );

// ---- One held chat (Todd, 2026-12-13) -----------------------------------------------------------

const household = { ...project, id: 'p-house', name: 'Household spending' };
const spending = { id: 'c-spend', title: 'Spending Analysis App', project: 'p-house', named: true, updated: '2026-12-13T10:00:00.000Z' };
const loose = { id: 'c-loose', title: 'Weekend', project: null, named: true, updated: '2026-12-12T10:00:00.000Z' };

function stateOf( conversationId, project = null, busy = false, held = null )
{
    return { type: 'session.state', model: 'm', busy, project, held_conversation: held,
        streams: [ { stream_id: 'stream-1', conversation_id: conversationId } ] };
}

/** The chat of the screenshot: begun in Household spending and talked to there. */
function talkingInTheProject( busy = false )
{
    return apply( [
        { type: 'projects.list', items: [ project, household ] },
        { type: 'conversations.list', items: [ spending, loose ] },
        { type: 'place.open', place: 'project', project: 'p-house' },
        stateOf( 'c-spend', 'p-house', busy ),
        { type: 'turn.send', stream_id: 'stream-1', text: 'Make me an app for my spending', attachment_ids: [] } ] );
}

function goingToTheWorkspaceShowsTheWorkspace()
{
    const there = talkingInTheProject();

    assert.equal( conversationShowsExchange( there ), true, 'at home the conversation has the area' );

    const away = reduce( there, { type: 'place.open', place: 'workspace' } );

    assert.equal( conversationShowsExchange( away ), false, 'the Workspace shows, not the project\'s chat' );
    assert.equal( barMode( away ), 'start', 'writing on the Workspace begins its own conversation' );
    assert.equal( pageForMessage( away ), null );
    assert.deepEqual( otherChat( away ), { id: 'c-spend', title: 'Spending Analysis App', where: 'Household spending', project: 'p-house',
        status: null } );

    const running = reduce( talkingInTheProject( true ), { type: 'place.open', place: 'workspace' } );

    assert.equal( conversationShowsExchange( running ), false );
    assert.equal( otherChat( running ).status, 'working', 'a reply under way is named working' );

    const back = reduce( away, { type: 'place.open', place: 'project', project: 'p-house' } );

    assert.equal( conversationShowsExchange( back ), true, 'back home it shows again' );
    assert.equal( otherChat( back ), null );
}

test( 'going to the Workspace from a project\'s chat shows the Workspace, the chat named beside the input', goingToTheWorkspaceShowsTheWorkspace );

function writingElsewhereHoldsTheChatAndTakingItUpSwapsThem()
{
    // The session keeps the chat on hold, and says which in its state.
    const away = reduce( talkingInTheProject(), { type: 'place.open', place: 'workspace' } );
    const fresh = apply( [ { type: 'conversation.new' }, stateOf( null, null, false, 'c-spend' ) ], away );

    assert.equal( otherChat( fresh ).id, 'c-spend', 'the chat before is on hold' );

    const begun = apply( [ { type: 'turn.send', stream_id: 'stream-1', text: 'What is on this week?', attachment_ids: [] },
        stateOf( 'c-loose', null, false, 'c-spend' ), { type: 'conversations.list', items: [ spending, loose ] } ], fresh );

    assert.equal( conversationShowsExchange( begun ), true );
    assert.equal( otherChat( begun ).id, 'c-spend', 'the held chat is named beside the input' );

    const resumed = reduce( begun, { type: 'conversation.resume', id: 'c-spend', project: 'p-house' } );

    assert.equal( resumed.place, 'project' );
    assert.equal( resumed.projectId, 'p-house' );
    assert.equal( resumed.opening, 'c-spend' );

    const swapped = apply( [ stateOf( 'c-spend', 'p-house', false, 'c-loose' ), { type: 'conversation.loaded', id: 'c-spend',
        messages: [ { role: 'user', content: 'Make me an app for my spending', attachments: null } ] } ], resumed );

    assert.equal( conversationShowsExchange( swapped ), true );
    assert.equal( otherChat( swapped ).id, 'c-loose', 'the two swap: one held chat' );
}

test( 'writing elsewhere holds the chat before, and taking it up again swaps the two', writingElsewhereHoldsTheChatAndTakingItUpSwapsThem );

function aReplyEndedAwayIsRepliedUntilThePersonGoesBack()
{
    const running = reduce( talkingInTheProject( true ), { type: 'place.open', place: 'workspace' } );
    const ended = apply( [ { type: 'turn.begin', stream_id: 'stream-1', turn_id: 'turn-1', conversation_id: 'c-spend' },
        { type: 'turn.end', stream_id: 'stream-1', turn_id: 'turn-1', finish: 'stop', answer: 'Done.' },
        stateOf( 'c-spend', 'p-house' ) ], running );

    assert.equal( ended.replied, 'c-spend' );
    assert.equal( otherChat( ended ).status, 'replied', 'the line says the reply ended' );

    // Going back to it clears it, and a reply that ends in sight is no news.
    const back = reduce( ended, { type: 'place.open', place: 'project', project: 'p-house' } );

    assert.equal( back.replied, null, 'seen once the person is back' );

    const there = apply( [ { type: 'turn.end', stream_id: 'stream-1', turn_id: 'turn-2', finish: 'stop', answer: 'Again.' } ], back );

    assert.equal( there.replied, null, 'a reply ended in sight is no news' );
}

test( 'a reply that ended while the person was away is replied until they go back to it', aReplyEndedAwayIsRepliedUntilThePersonGoesBack );

function anotherChatOpensOnceTheReplyEndsAndTheOneReplyingStays()
{
    const other = reduce( turnWithACall(), { type: 'turn.went', stream_id: 'stream-1', turn_id: 'turn-1', call_id: 'call-1',
        place: { view: 'chat', id: 'c-kyoto' }, text: 'Opened Kyoto' } );

    assert.equal( other.wentToChat, 'c-kyoto' );
    assert.equal( other.place, 'workspace', 'the pane left the reply before it ended' );
    assert.equal( reduce( other, { type: 'went.chat_opened' } ).wentToChat, null );

    const same = reduce( turnWithACall(), { type: 'turn.went', stream_id: 'stream-1', turn_id: 'turn-1', call_id: 'call-1',
        place: { view: 'chat', id: 'c-bar' }, text: 'Opened this chat' } );

    assert.equal( same.wentToChat, null );
}

test( 'another chat Mila opened opens once the reply ends, and the one replying stays', anotherChatOpensOnceTheReplyEndsAndTheOneReplyingStays );

function aChatOpenedAgainKeepsWhereMilaWent()
{
    const state = apply( [ { type: 'conversation.loaded', id: 'c-bar', messages: [
        { role: 'user', content: 'Open the calculator project', attachments: null },
        { role: 'assistant', content: 'Opened it.', thought: null, stats: null, tool_calls: [ { call_id: 'call-1', name: 'open_place',
            summary: 'Going to calculator', arguments: '{"place":"calculator"}', result: 'Opened the project Calculator app.',
            is_error: false, decision: null, went: { place: { view: 'project', id: 'p-calc' }, text: 'Opened Calculator app' } } ] } ] } ] );

    assert.equal( toolBlock( state ).went.text, 'Opened Calculator app' );
    assert.equal( state.place, 'workspace', 'opening a stored chat went somewhere again' );
}

test( 'a chat opened again keeps where Mila went, and goes nowhere', aChatOpenedAgainKeepsWhereMilaWent );

function severalPlacesInAnExposedChatAreThePersonsToChoose()
{
    const state = reduce( turnWithACall(), { type: 'turn.tool_approval', stream_id: 'stream-1', turn_id: 'turn-1', call_id: 'call-1',
        choices: [ 'allow_once', 'deny' ], places: [ { view: 'project', id: 'p-calc', name: 'Calculator app' },
            { view: 'chat', id: 'c-keys', name: 'Keys of the calculator' } ] } );

    assert.deepEqual( toolBlock( state ).places.map( ( place ) => place.name ), [ 'Calculator app', 'Keys of the calculator' ] );
    assert.deepEqual( toolBlock( reduce( turnWithACall(), { type: 'turn.tool_approval', stream_id: 'stream-1', turn_id: 'turn-1',
        call_id: 'call-1', choices: [ 'allow_once', 'deny' ] } ) ).places, [] );
}

test( 'several places that fit in an exposed chat are the person\'s to choose', severalPlacesInAnExposedChatAreThePersonsToChoose );

// ---- The mock, as the session answers ---------------------------------------------------------

function play( text )
{
    const clock = createClock( now );
    const events = [];
    const session = createMockSession( { scenario: 18, emit: ( message ) => events.push( message ), schedule: clock.schedule, cancel: clock.cancel, now: clock.now } );

    session.handle( { v: 1, type: 'ready' } );
    session.handle( { v: 1, type: 'turn.send', stream_id: 'stream-1', text, attachment_ids: [] } );
    clock.run();

    return events;
}

function scenario18OpensTheProjectAskedForWithoutAsking()
{
    const events = play( 'Open the calculator project' );
    const went = events.find( ( event ) => event.type === 'turn.went' );

    assert.deepEqual( went.place, { view: 'project', id: 'project-mock-calculator' } );
    assert.equal( events.some( ( event ) => event.type === 'turn.tool_approval' ), false, 'the person was asked' );

    const state = apply( events.map( ( event ) => ( { ...event } ) ) );

    assert.equal( state.place, 'project' );
    assert.equal( state.projectId, 'project-mock-calculator' );
}

test( 'scenario 18 opens the project asked for, without asking', scenario18OpensTheProjectAskedForWithoutAsking );

function scenario18FindsWhatAnEarlierChatSaidAndNamesIt()
{
    const events = play( 'What did we decide about Fushimi Inari earlier?' );
    const call = events.find( ( event ) => event.type === 'turn.tool_call' );
    const end = events.find( ( event ) => event.type === 'turn.end' );

    assert.equal( call.name, 'find_records' );
    assert.equal( events.some( ( event ) => event.type === 'turn.went' ), false );
    assert.match( end.answer, /Plan a three-day trip to Kyoto/ );

    const stored = events.filter( ( event ) => event.type === 'conversations.list' ).at( -1 ).items;

    // Only Mila or the person names a chat; the app leaves it a new chat until one does.
    assert.ok( stored.some( ( item ) => item.title === 'New chat' ) );
    assert.ok( !stored.some( ( item ) => item.title.startsWith( 'What did we decide' ) ) );
}

test( 'scenario 18 finds what an earlier chat said, and leaves the new chat for Mila to name', scenario18FindsWhatAnEarlierChatSaidAndNamesIt );
