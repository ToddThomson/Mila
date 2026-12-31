// What Mila understands (AssistantWhatTheModelIsTold.md 5.1 and 6): a project's clean note and its marked one, each shown
// and edited apart; instructions Mila suggested, which wait on the person; the action beside Next, which comes from the
// app's records, never the note's words; and the mock, which answers as the session does.

import { test } from 'node:test';
import assert from 'node:assert/strict';

import { createInitialState, reduce, projectState, workspaceOverview, suggestedInstructions, planRunSections, projectNextAction, needsYou } from '../state.js';
import { projectEventText, attentionLine } from '../format.js';
import { createMockSession } from '../mock/session.js';
import { createClock } from './clock.js';

const now = Date.UTC( 2026, 10, 21, 15, 0, 0 );
const hour = 60 * 60 * 1000;

function at( age )
{
    return new Date( now - age ).toISOString();
}

function apply( messages )
{
    let state = createInitialState();

    for ( const message of messages )
        state = reduce( state, message );

    return state;
}

function note( id, fields )
{
    return { id, kind: 'understanding', made: fields?.made ?? at( hour ), exposed: fields?.exposed ?? false,
        source: { kind: 'model', ref: { conversation: fields?.chat ?? 'c-soil', call: 'call-2' }, author: null },
        derived_from: [ { conversation: fields?.chat ?? 'c-soil' } ], summary: fields?.summary ?? 'Growing tomatoes.',
        questions: fields?.questions ?? [], next: fields?.next ?? 'Order the seeds.' };
}

function project( id, name, fields )
{
    return { v: 1, id, name, purpose: '', instructions: fields?.instructions ?? '', folders: [], created: at( 10 * hour ),
        updated: at( 10 * hour ), understanding: fields?.understanding ?? null, understanding_marked: fields?.marked ?? null,
        suggested_instructions: fields?.suggested ?? null };
}

function chat( id, projectId, fields )
{
    return { id, title: 'Chat ' + id, created: at( 5 * hour ), updated: at( 2 * hour ), model: 'm', folder: null, project: projectId,
        folder_from_project: false, progress: fields?.progress ?? null, plan: fields?.plan ?? null, failure: fields?.failure ?? null,
        finish: fields?.finish ?? 'stop', reply_start: fields?.reply_start ?? 'Hello', wrote: [], sent: [] };
}

function workspace( projects, chats )
{
    return apply( [ { type: 'projects.list', items: projects }, { type: 'conversations.list', items: chats ?? [] } ] );
}

function aSuggestionWaitsOnThePersonAndANoteNever()
{
    const suggested = { id: 'suggestion-1', instructions: 'Use centimetres.', made: at( hour ), conversation: 'c-soil', exposed: false };
    const state = workspace( [ project( 'p-garden', 'Garden', { understanding: note( 'note-1' ), marked: note( 'note-2', { exposed: true } ) } ),
        project( 'p-calc', 'Calculator', { suggested } ) ] );

    assert.equal( projectState( state, 'p-garden' ), 'quiet', 'a note made its project wait' );
    assert.equal( projectState( state, 'p-calc' ), 'waiting' );
    assert.deepEqual( suggestedInstructions( state ).map( ( held ) => held.id ), [ 'p-calc' ] );
    assert.deepEqual( workspaceOverview( state ).waitingProjects.map( ( summary ) => summary.project.id ), [ 'p-calc' ] );
}

test( 'a suggestion waits on the person, and a note never', aSuggestionWaitsOnThePersonAndANoteNever );

function theActionBesideNextComesFromTheAppsRecordsNotTheNote()
{
    const stopped = { steps: 3, finished: 1, current: 'Add cases' };
    const projects = [ project( 'p-garden', 'Garden', { understanding: note( 'note-1', { next: 'Click Answer and continue.' } ) } ),
        project( 'p-calc', 'Calculator' ), project( 'p-trip', 'Trip' ) ];
    const state = workspace( projects, [ chat( 'c-plan', 'p-calc', { progress: stopped } ), chat( 'c-cut', 'p-trip', { finish: 'length' } ),
        chat( 'c-soil', 'p-garden' ) ] );

    assert.equal( projectNextAction( state, 'p-garden' ), null, 'the note\'s words made an action' );
    assert.deepEqual( projectNextAction( state, 'p-calc' ), { label: 'Open the chat', action: 'open-conversation', identifier: 'c-plan' } );
    assert.deepEqual( projectNextAction( state, 'p-trip' ), { label: 'Ask Mila to finish', action: 'finish-reply', identifier: 'c-cut' } );
}

// 2026-12-19: a failed plan offered "Answer and continue" with nothing asked, which no one would press.
function aPlanThatFailedSaysWhereAndWhyAndOpensTheChatBesideOneThatAsks()
{
    const failedPlan = [ { text: 'Write CMakeLists.txt.', status: 'done' }, { text: 'Write the source.', status: 'failed' },
        { text: 'Build it.', status: 'pending' } ];
    const asking = { steps: 3, finished: 1, current: 'Build it.' };
    // 2026-12-19, of a step left open by a reply with no words: *Answer Mila* meant nothing.
    const silentPlan = [ { text: 'Write CMakeLists.txt.', status: 'done' }, { text: 'Write the source.', status: 'in_progress' } ];
    const state = workspace( [ project( 'p-calc', 'Calculator' ), project( 'p-trip', 'Trip' ), project( 'p-quiet', 'Quiet' ) ], [
        chat( 'c-failed', 'p-calc', { plan: failedPlan, progress: { steps: 3, finished: 1, current: 'Build it.' }, failure: 'Failed: cmake --build build' } ),
        chat( 'c-asks', 'p-trip', { progress: asking, reply_start: 'Which compiler should I use?' } ),
        chat( 'c-quiet', 'p-quiet', { plan: silentPlan, progress: { steps: 2, finished: 1, current: 'Write the source.' }, reply_start: '',
            failure: 'Mila stopped without finishing.' } ) ] );
    const rows = needsYou( state );
    const failed = rows.find( ( row ) => row.item.id === 'c-failed' );
    const asks = rows.find( ( row ) => row.item.id === 'c-asks' );
    const quiet = rows.find( ( row ) => row.item.id === 'c-quiet' );

    assert.equal( failed.kind, 'failed' );
    assert.equal( attentionLine( failed ), 'Stopped at step 2 of 3: Write the source. Failed: cmake --build build' );
    assert.deepEqual( projectNextAction( state, 'p-calc' ), { label: 'Open the chat', action: 'open-conversation', identifier: 'c-failed' } );

    assert.equal( quiet.kind, 'failed', 'a reply with no words asked nothing' );
    assert.equal( attentionLine( quiet ), 'Stopped at step 2 of 2: Write the source. Mila stopped without finishing.' );

    assert.equal( asks.kind, 'plan' );
    assert.equal( attentionLine( asks ), 'Which compiler should I use?' );
    assert.deepEqual( projectNextAction( state, 'p-trip' ), { label: 'Open the chat', action: 'open-conversation', identifier: 'c-asks' } );
}

test( 'a plan that failed says where and why and opens the chat, beside one that asks', aPlanThatFailedSaysWhereAndWhyAndOpensTheChatBesideOneThatAsks );

test( 'the action beside Next comes from the app\'s records, never the note\'s words', theActionBesideNextComesFromTheAppsRecordsNotTheNote );

function everyNoteEventIsSaidInWords()
{
    for ( const kind of [ 'understanding.noted', 'understanding.marked', 'project.instructions', 'instructions.suggested', 'instructions.declined',
        'file.made', 'file.renamed', 'understanding.waiting', 'understanding.accepted', 'understanding.declined',
        'understanding.edited', 'understanding.cleared' ] )
    {
        const text = projectEventText( { kind, project: 'p-garden', name: 'Garden' }, 'Garden', null );

        assert.notEqual( text, 'Changed a project', kind + ' has no words' );
        assert.ok( text.includes( 'Garden' ), kind + ': ' + text );
    }

    assert.ok( projectEventText( { kind: 'understanding.cleared', because: 'chat.deleted' }, 'Garden', null ).includes( 'deleted' ) );
}

test( 'every note event is said in words', everyNoteEventIsSaidInWords );

function startScenario20()
{
    const clock = createClock( now );
    const events = [];
    const session = createMockSession( { scenario: 20, emit: ( message ) => events.push( message ), schedule: clock.schedule, cancel: clock.cancel, now: clock.now } );

    session.handle( { v: 1, type: 'ready' } );
    clock.run();

    const send = ( message ) =>
    {
        const before = events.length;

        session.handle( { v: 1, ...message } );
        clock.run();

        return events.slice( before );
    };

    const listed = () => events.filter( ( event ) => event.type === 'projects.list' ).at( -1 ).items;
    const named = ( name ) => listed().find( ( item ) => item.name === name );

    return { send, named };
}

function eachNoteIsEditedAndClearedApartAndKeepsItsMark()
{
    const { send, named } = startScenario20();
    const calculator = () => named( 'Calculator app' );
    const clean = calculator().understanding.id;
    const marked = calculator().understanding_marked.id;

    send( { type: 'project.update', id: calculator().id, note: marked, understanding: { summary: 'In my words.', questions: [ 'One?' ], next: 'Sow.' } } );

    assert.equal( calculator().understanding_marked.summary, 'In my words.' );
    assert.deepEqual( calculator().understanding_marked.questions, [ 'One?' ] );
    assert.equal( calculator().understanding_marked.exposed, true, 'an edit removed the mark' );
    assert.equal( calculator().understanding_marked.source.author, 'person' );
    assert.equal( calculator().understanding.id, clean, 'the edit of one note changed the other' );

    const refused = send( { type: 'project.update', id: calculator().id, note: marked, understanding: null } );

    assert.ok( refused.some( ( event ) => event.type === 'error' ), 'a note written again since was cleared' );
    assert.notEqual( calculator().understanding_marked, null );

    send( { type: 'project.update', id: calculator().id, note: clean, understanding: null } );

    assert.equal( calculator().understanding, null );
    assert.notEqual( calculator().understanding_marked, null );
}

test( 'each note is edited and cleared apart, and keeps its mark', eachNoteIsEditedAndClearedApartAndKeepsItsMark );

function suggestedInstructionsAreInForceOnlyOnceUsed()
{
    for ( const decision of [ 'use', 'decline' ] )
    {
        const { send, named } = startScenario20();
        const calculator = () => named( 'Calculator app' );
        const suggested = calculator().suggested_instructions;

        assert.equal( calculator().instructions, '' );
        assert.ok( send( { type: 'instructions.decide', project: calculator().id, id: 'another', decision } ).some( ( event ) => event.type === 'error' ) );
        assert.notEqual( calculator().suggested_instructions, null );

        send( { type: 'instructions.decide', project: calculator().id, id: suggested.id, decision } );

        assert.equal( calculator().suggested_instructions, null );
        assert.equal( calculator().instructions, decision === 'use' ? suggested.instructions : '' );
    }

    const { send, named } = startScenario20();

    send( { type: 'project.update', id: named( 'Calculator app' ).id, instructions: 'Mine.' } );
    assert.equal( named( 'Calculator app' ).suggested_instructions, null, 'the person\'s own words left the suggestion waiting' );
}

test( 'suggested instructions are in force only once the person uses them', suggestedInstructionsAreInForceOnlyOnceUsed );

function aNewChatInAProjectIsGivenItsNoteAndMilaNotesWhatTheTurnChanged()
{
    const { send, named } = startScenario20();
    const kyoto = named( 'Kyoto in November' );

    send( { type: 'conversation.new' } );

    const turn = send( { type: 'turn.send', stream_id: 'stream-1', text: 'Which ryokan did we settle on, and what is left to book?', attachment_ids: [],
        focus: kyoto.id } );
    const calls = turn.filter( ( event ) => event.type === 'turn.tool_call' ).map( ( event ) => event.name );

    assert.deepEqual( calls, [ 'read_project_notes', 'note_understanding' ] );
    assert.ok( turn.findIndex( ( event ) => event.type === 'turn.tool_call' ) < turn.findIndex( ( event ) => event.type === 'turn.text' ),
        'the note was given after the reply began' );
    assert.ok( named( 'Kyoto in November' ).understanding.summary.endsWith( 'The person asked what is left to book.' ) );

    const later = send( { type: 'turn.send', stream_id: 'stream-1', text: 'And the temples?', attachment_ids: [], focus: kyoto.id } );

    assert.ok( !later.some( ( event ) => event.type === 'turn.tool_call' && event.name === 'read_project_notes' ),
        'a chat under way was given the note again' );
}

test( 'a new chat written in a project is given its note, and Mila notes what the turn changed', aNewChatInAProjectIsGivenItsNoteAndMilaNotesWhatTheTurnChanged );

function deletingTheChatANoteRestsOnClearsIt()
{
    const { send, named } = startScenario20();

    send( { type: 'conversation.delete', id: 'conversation-3' } );

    assert.equal( named( 'Kyoto in November' ).understanding, null );
}

test( 'deleting the chat a note rests on clears it', deletingTheChatANoteRestsOnClearsIt );

test( 'a suggestion stands beside the step it was made in, never folded into it', () =>
{
    const call = ( id, name, args, fields = {} ) => ( { kind: 'tool', id, name, arguments: JSON.stringify( args ), result: 'Done.', isError: false, ...fields } );
    const items = planRunSections( 'entry-1', [ call( 'a', 'update_step', { step: 1, status: 'in_progress' } ),
        call( 'b', 'change_project', { instructions: 'Use centimetres.' }, { offer: { kind: 'instructions', id: 's', state: 'waiting' } } ),
        call( 'c', 'read_file', { path: 'a.txt' } ), call( 'd', 'update_step', { step: 1, status: 'done' } ) ], [ { text: 'Build', status: 'done' } ] );

    assert.deepEqual( items.map( ( item ) => item.kind ), [ 'step', 'block' ] );
    assert.deepEqual( items[ 0 ].blocks.map( ( block ) => block.id ), [ 'a', 'c', 'd' ] );
    assert.equal( items[ 1 ].block.id, 'b' );
} );
