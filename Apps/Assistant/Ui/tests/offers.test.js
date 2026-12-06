// Mila proposes structure (AssistantInterface.md 5.4 and 6): Mila asks in its own words, and on the person's yes its
// make_project or move_to_project call does it at once; the record is kept on the call and drawn from it, a project Mila
// made is undone while nothing has changed it, and the mock's scenario 19 answers as the session would.

import { test } from 'node:test';
import assert from 'node:assert/strict';

import { createInitialState, reduce, suggestions, workspaceOverview } from '../state.js';
import { barPrompt, gatheredLine } from '../format.js';
import { createMockSession } from '../mock/session.js';
import { createClock } from './clock.js';

const now = Date.UTC( 2026, 11, 21, 15, 0, 0 );

function apply( messages, state = createInitialState() )
{
    for ( const message of messages )
        state = reduce( state, message );

    return state;
}

const made = { kind: 'project', state: 'accepted', name: 'Garden', purpose: 'Growing vegetables', project: 'p-garden',
    chats: [ { id: 'c-beds', title: 'Raised beds' }, { id: 'c-soil', title: 'Soil' } ], time: '2026-12-21T14:00:00.000Z' };

function chatItem( id, title, offers = [], project = null )
{
    return { id, title, created: '2026-12-21T10:00:00.000Z', updated: '2026-12-21T14:00:00.000Z', project, offers };
}

function turnThatMadeAProject()
{
    return apply( [
        { type: 'session.state', model: 'm', busy: true, streams: [ { stream_id: 'stream-1', conversation_id: 'c-beds' } ] },
        { type: 'turn.begin', turn_id: 'turn-1', conversation_id: 'c-beds' },
        { type: 'turn.tool_call', turn_id: 'turn-1', round: 1, call_id: 'call-1', name: 'make_project',
            summary: 'Making the project Garden', arguments: '{}' },
        { type: 'turn.offer', turn_id: 'turn-1', call_id: 'call-1', offer: made },
        { type: 'turn.end', turn_id: 'turn-1', finish: 'stop', answer: 'Made it.', message: 1 } ] );
}

function whatACallMadeIsKeptOnIt()
{
    const state = turnThatMadeAProject();

    assert.deepEqual( state.transcript[ 0 ].blocks.find( ( block ) => block.kind === 'tool' ).offer, made );
}

test( 'what a call made is kept on it', whatACallMadeIsKeptOnIt );

function aStoredChatOpensWithWhatItsCallsMadeAndAnOlderAppLine()
{
    // A chat stored before 2026-11-28 may hold the app's line where words answered an offer; it still opens.
    const state = reduce( createInitialState(), { type: 'conversation.loaded', id: 'c-beds', messages: [
        { role: 'user', content: 'Raised beds?', attachments: null },
        { role: 'assistant', content: 'Made it.', thought: null, stats: null, tool_calls: [ { call_id: 'call-1', name: 'make_project',
            summary: 'Making the project Garden', arguments: '{}', result: 'Made', is_error: false, decision: null, offer: made } ] },
        { role: 'user', content: 'yes', attachments: null },
        { role: 'assistant', content: 'Made the project Garden.', thought: null, stats: null, tool_calls: null, app: true } ] } );

    assert.deepEqual( state.transcript[ 1 ].blocks[ 0 ].offer, made );
    assert.equal( state.transcript[ 3 ].app, true );
    assert.equal( state.transcript[ 3 ].answer, '', 'the app\'s line is no reply to keep' );
}

test( 'a stored chat opens with what its calls made, and an older app line', aStoredChatOpensWithWhatItsCallsMadeAndAnOlderAppLine );

function aProjectUndoneOnTheOverviewReachesTheOpenChat()
{
    const state = turnThatMadeAProject();
    const listed = reduce( state, { type: 'conversations.list', items: [
        chatItem( 'c-beds', 'Raised beds', [ { ...made, state: 'undone', message: 1, call_id: 'call-1' } ] ) ] } );

    assert.equal( listed.transcript[ 0 ].blocks.find( ( block ) => block.kind === 'tool' ).offer.state, 'undone' );

    const again = reduce( listed, { type: 'conversations.list', items: listed.conversations } );

    assert.equal( again.transcript, listed.transcript, 'a record unchanged leaves the transcript as it was' );
}

test( 'a project undone on the overview reaches the open chat', aProjectUndoneOnTheOverviewReachesTheOpenChat );

function theOverviewShowsEachProjectMilaMadeThatCanBeUndoneAndNothingWaiting()
{
    const state = apply( [
        { type: 'projects.list', items: [ { id: 'p-garden', name: 'Garden', folders: [], created: '2026-12-21T13:00:00.000Z',
            updated: '2026-12-21T13:00:00.000Z', undo: true }, { id: 'p-old', name: 'Old', folders: [], undo: false } ] },
        { type: 'conversations.list', items: [
            // An offer a chat stored before 2026-11-28 left open is not drawn: nothing waits on the overview (5.4).
            chatItem( 'c-beds', 'Raised beds', [ { ...made, message: 1, call_id: 'call-1', state: 'undecided', project: undefined } ] ),
            chatItem( 'c-kept', 'Made', [ { ...made, message: 1, call_id: 'call-1', time: '2026-12-21T12:00:00.000Z' } ], 'p-garden' ),
            chatItem( 'c-old', 'Old', [ { ...made, message: 1, call_id: 'call-1', project: 'p-old' } ], 'p-old' ),
            chatItem( 'c-move', 'Move', [ { kind: 'move', state: 'accepted', name: 'Garden', project: 'p-garden', message: 1, call_id: 'call-1' } ] ) ] } ] );

    const rows = suggestions( state );

    assert.deepEqual( rows.map( ( row ) => [ row.kind, row.item.id ] ), [ [ 'made', 'c-kept' ] ] );
    assert.equal( rows[ 0 ].project.id, 'p-garden' );
    assert.equal( workspaceOverview( state ).suggested.length, 1 );
    assert.equal( workspaceOverview( state ).waiting.length, 0, 'a project made waits on nobody' );
}

test( 'the overview shows each project Mila made that can be undone, and nothing waiting', theOverviewShowsEachProjectMilaMadeThatCanBeUndoneAndNothingWaiting );

function newProjectInTheSidebarAsksMilaUntilSomethingIsSent()
{
    const asking = apply( [ { type: 'conversation.new' }, { type: 'project.ask' } ] );

    assert.equal( asking.askingForProject, true );
    assert.equal( barPrompt( 'workspace', null, asking.askingForProject ), 'Tell Mila what the project is for' );
    assert.equal( barPrompt( 'chat', null, true ), 'Reply to Mila' );
    assert.equal( reduce( asking, { type: 'turn.send', text: 'A garden', attachment_ids: [] } ).askingForProject, false );
    assert.equal( reduce( asking, { type: 'place.open', place: 'activity' } ).askingForProject, false );
}

test( 'New project in the sidebar asks Mila, until something is sent', newProjectInTheSidebarAsksMilaUntilSomethingIsSent );

function aProjectNamesTheChatsItGathersAndThisChatInTheOneThatMadeIt()
{
    const gathering = { chats: [ { id: 'c-here', title: 'Load CSV' }, { id: 'c-b', title: 'Compare' }, { id: 'c-c', title: 'Plot' } ] };

    assert.equal( gatheredLine( gathering ), 'Gathers “Load CSV”, “Compare” and “Plot”' );
    assert.equal( gatheredLine( gathering, 'c-here' ), 'Gathers this chat, “Compare” and “Plot”' );
    assert.equal( gatheredLine( { chats: [ gathering.chats[ 0 ], gathering.chats[ 1 ] ] }, 'c-here' ), 'Gathers this chat and “Compare”' );
    assert.equal( gatheredLine( { chats: [ { id: 'c-here', title: 'Load CSV' } ] }, 'c-here' ), 'Gathers this chat' );
}

test( 'a project names the chats it gathers, and this chat in the one that made it', aProjectNamesTheChatsItGathersAndThisChatInTheOneThatMadeIt );

// ---- The mock, as the session answers ---------------------------------------------------------

function startScenario19()
{
    const clock = createClock( now );
    const events = [];
    const session = createMockSession( { scenario: 19, emit: ( message ) => events.push( message ), schedule: clock.schedule, cancel: clock.cancel, now: clock.now } );

    session.handle( { v: 1, type: 'ready' } );

    const say = ( text ) =>
    {
        const before = events.length;

        session.handle( { v: 1, type: 'turn.send', stream_id: 'stream-1', text, attachment_ids: [] } );
        clock.run();

        return events.slice( before );
    };

    const latest = ( type ) => events.filter( ( event ) => event.type === type ).at( -1 );

    return { session, events, say, latest };
}

function scenario19AsksInWordsAndTheYesHasMilaMakeTheProject()
{
    const { say, latest, session } = startScenario19();
    const asked = say( 'Help me load my CSV files into DuckDB' );

    // Asked in Mila's words, with no call and nothing waiting (5.4).
    assert.equal( asked.some( ( event ) => event.type === 'turn.tool_call' || event.type === 'turn.offer' ), false );
    assert.match( asked.filter( ( event ) => event.type === 'turn.text' && event.channel === 'answer' ).map( ( event ) => event.text ).join( '' ),
        /Shall I gather both chats into a project called \*\*CSV analytics\*\*\?/ );

    // Any yes, in the person's words: Mila reads it and makes the project, with no question from the app.
    const answered = say( 'That sounds good' );
    const call = answered.find( ( event ) => event.type === 'turn.tool_call' );
    const recorded = answered.find( ( event ) => event.type === 'turn.offer' );

    assert.equal( call.name, 'make_project' );
    assert.equal( answered.some( ( event ) => event.type === 'turn.tool_approval' ), false, 'agreed in words, it runs unasked' );
    assert.equal( answered.some( ( event ) => event.type === 'turn.answered' ), false, 'the app adds no line of its own' );
    assert.equal( recorded.offer.state, 'accepted' );
    assert.match( answered.find( ( event ) => event.type === 'turn.tool_result' ).result,
        /moved this chat into it: this conversation is now the project's first session/ );
    assert.ok( answered.some( ( event ) => event.type === 'turn.text' && event.channel === 'answer' ), 'Mila says what happens next' );

    const project = latest( 'projects.list' ).items.find( ( candidate ) => candidate.name === 'CSV analytics' );

    assert.equal( project.undo, true );
    assert.equal( recorded.offer.project, project.id );

    // The chat that asked moves in, and the earlier one it named is gathered (AssistantProjects.md 7.4, Todd, 2026-12-06).
    const asking = answered.find( ( event ) => event.type === 'turn.begin' ).conversation_id;
    const chats = latest( 'conversations.list' ).items;

    assert.equal( chats.find( ( item ) => item.id === asking ).project, project.id );
    assert.equal( recorded.offer.moved, true );
    assert.equal( chats.find( ( item ) => item.id === 'conversation-7' ).project, project.id );
    assert.equal( chats.find( ( item ) => item.id === asking ).offers[ 0 ].state, 'accepted' );
    assert.equal( latest( 'activity.list' ).items.some( ( event ) => event.kind === 'suggestion.made' ), false );

    // Undone while nothing has changed it: the project goes and its chats return to no project.
    session.handle( { v: 1, type: 'project.undo', id: project.id } );

    assert.equal( latest( 'projects.list' ).items.some( ( candidate ) => candidate.id === project.id ), false );
    assert.equal( latest( 'conversations.list' ).items.find( ( item ) => item.id === 'conversation-7' ).project, null );
    assert.equal( latest( 'conversations.list' ).items.find( ( item ) => item.id === asking ).offers[ 0 ].state, 'undone' );
    assert.ok( latest( 'activity.list' ).items.some( ( event ) => event.kind === 'project.undone' ) );
}

test( 'scenario 19 asks in words, and the person\'s yes has Mila make the project', scenario19AsksInWordsAndTheYesHasMilaMakeTheProject );

function scenario19AnythingElseGoesOnWithNothingMade()
{
    const { say, latest } = startScenario19();
    say( 'Help me load my CSV files into DuckDB' );

    const replied = say( 'And how do I query them?' );

    assert.ok( replied.some( ( event ) => event.type === 'turn.text' ), 'Mila answers it' );
    assert.equal( replied.some( ( event ) => event.type === 'turn.tool_call' ), false );
    assert.equal( latest( 'projects.list' ).items.some( ( project ) => project.name === 'CSV analytics' ), false );
}

test( 'scenario 19: anything else goes on, and nothing is made', scenario19AnythingElseGoesOnWithNothingMade );

function scenario19AsksAboutAMoveAndTheYesMovesTheChat()
{
    const { say, latest } = startScenario19();
    const asked = say( 'This belongs with the calculator' );

    assert.equal( asked.some( ( event ) => event.type === 'turn.tool_call' ), false, 'asked in words first' );

    const answered = say( 'Sure' );

    assert.equal( answered.find( ( event ) => event.type === 'turn.tool_call' ).name, 'move_to_project' );
    assert.match( answered.find( ( event ) => event.type === 'turn.tool_result' ).result, /Moved this chat into the project Calculator app\./ );

    const moved = latest( 'activity.list' ).items.find( ( event ) => event.kind === 'chat.moved' && event.who === 'mila' );

    assert.equal( moved.project, 'project-mock-calculator' );
    assert.equal( latest( 'conversations.list' ).items.find( ( item ) => item.id === moved.conversation ).project, 'project-mock-calculator' );
}

test( 'scenario 19 asks about a move, and the yes moves the chat', scenario19AsksAboutAMoveAndTheYesMovesTheChat );
