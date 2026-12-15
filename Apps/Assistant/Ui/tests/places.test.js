// Going somewhere by asking (AssistantInterface.md 5.2): the pane follows turn.went as a click would take it, the call
// keeps the line saying where Mila went, a chat opens once the reply ends, several places in an exposed chat are the
// person's to choose, and the mock's scenario 18 answers as the session would.

import { test } from 'node:test';
import assert from 'node:assert/strict';

import { createInitialState, reduce, barMode, conversationShowsExchange, otherChat } from '../state.js';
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

    // The conversation goes on in the project Mila opened, its focus now (AssistantMasterSession.md 4.2).
    assert.equal( barMode( went ), 'continue', 'the next question goes on in the project Mila opened' );

    // A kept chat goes on where Mila took the person from it.
    const kept = apply( [ { type: 'conversations.list', items: [ { id: 'c-bar', title: 'Planning', project: null, named: true } ] } ], went );

    assert.equal( barMode( kept ), 'continue' );
    assert.equal( conversationShowsExchange( kept ), true );

    // A project the person opens themselves is not a switch (Todd, 2026-12-13): the conversation folds back and its page
    // shows, and writing there goes on with the conversation, the project its focus (AssistantMasterSession.md 7).
    const other = { ...project, id: 'p-other', name: 'Other' };
    const clicked = apply( [ { type: 'projects.list', items: [ project, other ] }, { type: 'place.open', place: 'project', project: 'p-other' } ], kept );

    assert.equal( conversationShowsExchange( clicked ), false );
    assert.equal( barMode( clicked ), 'continue' );
    assert.equal( clicked.place, 'project', 'the message stays where it is written' );
    assert.equal( otherChat( clicked ), null, 'at rest, nothing is said over the input' );
    assert.equal( reduce( went, { type: 'conversation.new' } ).raised, false );

    const written = reduce( clicked, { type: 'turn.send', stream_id: 'stream-1', text: 'And here?', attachment_ids: [] } );

    assert.equal( conversationShowsExchange( written ), true, 'writing raises it over the place' );
    assert.equal( written.place, 'project' );
}

test( 'the conversation goes on in a project Mila opened, and where the person writes', theBarGoesOnWithTheConversationInTheProjectItOpened );

function aReplyThatTookThePersonSomewhereGoesOnThere()
{
    const state = reduce( turnWithACall(), { type: 'turn.went', stream_id: 'stream-1', turn_id: 'turn-1',
        call_id: 'call-1', place: { view: 'projects', id: null }, text: 'Opened All projects' } );

    assert.equal( state.place, 'projects' );
    assert.equal( conversationShowsExchange( state ), true, 'the reply goes on where it took the person' );
}

test( 'a reply that took the person somewhere goes on there', aReplyThatTookThePersonSomewhereGoesOnThere );

// ---- The conversation beside the input (Todd, 2026-12-13) ----------------------------------------

const household = { ...project, id: 'p-house', name: 'Household spending' };
const spending = { id: 'c-spend', title: 'Spending Analysis App', project: 'p-house', named: true, updated: '2026-12-13T10:00:00.000Z' };
const loose = { id: 'c-loose', title: 'Weekend', project: null, named: true, updated: '2026-12-12T10:00:00.000Z' };

function stateOf( conversationId, project = null, busy = false )
{
    return { type: 'session.state', model: 'm', busy, project,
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

function goingSomewhereFoldsTheConversationBackToThePlace()
{
    const there = talkingInTheProject();

    assert.equal( conversationShowsExchange( there ), true, 'sent, the conversation rises over the place' );

    const away = reduce( there, { type: 'place.open', place: 'workspace' } );

    assert.equal( conversationShowsExchange( away ), false, 'the Workspace shows' );
    assert.equal( barMode( away ), 'continue', 'writing on the Workspace goes on with the conversation' );
    assert.equal( otherChat( away ), null, 'at rest, no word over the input' );

    const running = reduce( talkingInTheProject( true ), { type: 'place.open', place: 'workspace' } );

    assert.equal( conversationShowsExchange( running ), false );
    assert.deepEqual( otherChat( running ), { id: 'c-spend', title: 'Spending Analysis App', where: 'Household spending',
        project: 'p-house', status: 'working' }, 'a reply under way is named working' );

    // Its word raises it again, over the place the person is in; going back to the project does not.
    const raised = reduce( running, { type: 'conversation.raise' } );

    assert.equal( conversationShowsExchange( raised ), true );
    assert.equal( raised.place, 'workspace' );
    assert.equal( otherChat( raised ), null );
    assert.equal( conversationShowsExchange( reduce( away, { type: 'place.open', place: 'project', project: 'p-house' } ) ), false );

    // Folded by the person, as Escape does.
    assert.equal( conversationShowsExchange( reduce( raised, { type: 'conversation.fold' } ) ), false );
}

test( 'going somewhere folds the conversation back to the place, a reply under way said in a word', goingSomewhereFoldsTheConversationBackToThePlace );

function aReplyEndedAwayIsRepliedUntilThePersonGoesBack()
{
    const running = reduce( talkingInTheProject( true ), { type: 'place.open', place: 'workspace' } );
    const ended = apply( [ { type: 'turn.begin', stream_id: 'stream-1', turn_id: 'turn-1', conversation_id: 'c-spend' },
        { type: 'turn.end', stream_id: 'stream-1', turn_id: 'turn-1', finish: 'stop', answer: 'Done.' },
        stateOf( 'c-spend', 'p-house' ) ], running );

    assert.equal( ended.replied, 'c-spend' );
    assert.equal( otherChat( ended ).status, 'replied', 'the line says the reply ended' );

    // Raising it clears it, and a reply that ends in sight is no news.
    const back = reduce( ended, { type: 'conversation.raise' } );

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
