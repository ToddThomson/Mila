// A plan is part of the conversation (MilaAssistant.md 3.1): a project's one plan is drawn on the call that made it, each
// step as it stands, and nothing of it is pinned above the bar.

import { test } from 'node:test';
import assert from 'node:assert/strict';

import { createInitialState, reduce } from '../state.js';
import { readableArguments, namedLine } from '../format.js';

function apply( messages )
{
    let state = createInitialState();

    for ( const message of messages )
        state = reduce( state, message );

    return state;
}

const sessionState = { v: 1, type: 'session.state', model: 'gemma-4-12b-it-q4_0', busy: false, modalities: [],
    streams: [ { stream_id: 's', parent_stream_id: null, conversation_id: 'c1', busy: false } ] };

/** The project's plan as the session sends it: @p steps, made by the call that was given @p id. */
function projects( id, steps, conversation = 'c1' )
{
    return { type: 'projects.list', items: [ { id: 'p-hello', name: 'Hello', plan: { id, conversation, steps, progress: null } } ] };
}

const begin = { type: 'turn.begin', turn_id: 't1', conversation_id: 'c1' };
const proposed = { type: 'turn.tool_call', turn_id: 't1', round: 1, call_id: 'p1', name: 'propose_plan', summary: 'Proposing a plan',
    arguments: JSON.stringify( { steps: '1. Write main.cpp\n2. Build it\n3. Run it' } ) };
const approved = { type: 'turn.tool_result', turn_id: 't1', call_id: 'p1', result: 'The user approved the plan of 3 steps.', is_error: false,
    plan_id: 'plan-1' };

function planBlock( state )
{
    return state.transcript[ 0 ].blocks.find( ( block ) => block.callId === 'p1' );
}

function thePlanIsKeptOnTheCallThatProposedItAsItStands()
{
    const plan = [ { text: 'Write main.cpp', status: 'done' }, { text: 'Build it', status: 'in_progress' }, { text: 'Run it', status: 'pending' } ];
    const state = apply( [ sessionState, begin, proposed, approved, projects( 'plan-1', plan ) ] );

    assert.deepEqual( planBlock( state ).plan, plan );
}

test( 'the plan is kept on the call that proposed it, as it stands', thePlanIsKeptOnTheCallThatProposedItAsItStands );

function aDeclinedProposalIsNotTheChatsPlan()
{
    const plan = [ { text: 'Write main.cpp', status: 'pending' } ];
    const declined = { type: 'turn.tool_result', turn_id: 't1', call_id: 'p1', result: 'The user declined the plan.', is_error: false };
    let state = apply( [ sessionState, begin, proposed, declined ] );

    // Marked as the window marks a call the person declined.
    state = { ...state, transcript: state.transcript.map( ( entry ) => ( { ...entry,
        blocks: entry.blocks.map( ( block ) => block.callId === 'p1' ? { ...block, decision: 'deny' } : block ) } ) ) };
    state = reduce( state, projects( 'plan-1', plan ) );

    assert.equal( planBlock( state ).plan, undefined );
}

test( 'a declined proposal is not the chat\'s plan', aDeclinedProposalIsNotTheChatsPlan );

function aLaterPlanMarksTheLaterProposal()
{
    const second = { type: 'turn.tool_call', turn_id: 't2', round: 1, call_id: 'p2', name: 'propose_plan', summary: 'Proposing a plan',
        arguments: JSON.stringify( { steps: 'Add a test' } ) };
    const secondApproved = { type: 'turn.tool_result', turn_id: 't2', call_id: 'p2', result: 'The user approved the plan of 1 steps.', is_error: false,
        plan_id: 'plan-2' };
    const plan = [ { text: 'Add a test', status: 'pending' } ];
    const state = apply( [ sessionState, begin, proposed, approved, { type: 'turn.begin', turn_id: 't2', conversation_id: 'c1' },
        second, secondApproved, projects( 'plan-2', plan ) ] );
    const later = state.transcript.at( -1 ).blocks.find( ( block ) => block.callId === 'p2' );

    assert.deepEqual( later.plan, plan );
    assert.equal( planBlock( state ).plan, undefined, 'the earlier proposal keeps its steps as proposed' );
}

test( 'a later plan marks the later proposal, not the earlier one', aLaterPlanMarksTheLaterProposal );

function anEarlierChatOpenedShowsThePlanItMadeWhileTheProjectHasIt()
{
    const steps = [ { text: 'Write main.cpp', status: 'done' }, { text: 'Build it', status: 'failed' } ];
    const call = { call_id: 'p1', name: 'make_plan', summary: 'Making a plan', arguments: proposed.arguments, decision: 'allow_once', result: 'made',
        is_error: false };
    const loaded = ( fields, plan ) => ( { type: 'conversation.loaded', id: 'c-earlier', title: 'Hello', model: '', folder: null, project: 'p-hello', plan,
        view: true, ended: true, messages: [ { role: 'assistant', content: 'Made.', thought: null, stats: null, tool_calls: [ { ...call, ...fields } ] } ] } );
    const shown = ( ...messages ) => apply( [ sessionState, ...messages ] ).transcript[ 0 ].blocks[ 0 ].plan;

    assert.deepEqual( shown( projects( 'plan-1', steps, 'c9' ), loaded( { plan_id: 'plan-1' }, null ) ), steps, 'worked on since by another chat' );
    assert.equal( shown( projects( 'plan-2', steps ), loaded( { plan_id: 'plan-1' }, null ) ), undefined, 'another plan has its place' );
    assert.deepEqual( shown( projects( 'plan-2', [] ), loaded( {}, steps ) ), steps, 'a chat stored with a plan of its own keeps showing it' );
}

test( 'an earlier chat shows the plan it made while the project has it', anEarlierChatOpenedShowsThePlanItMadeWhileTheProjectHasIt );

// Walk, 2026-11-29: the call's arguments showed a plan's steps as "\n2", "\n3".
function aCallsArgumentsReadAsWrittenBesideOnesThatAreNotText()
{
    const steps = JSON.stringify( { steps: '1. Write main.cpp\n2. Build it\n3. Run it' } );

    assert.equal( readableArguments( steps ), 'steps:\n  1. Write main.cpp\n  2. Build it\n  3. Run it' );
    assert.equal( readableArguments( JSON.stringify( { command: 'cmake --build build', time_seconds: 300, network: false } ) ),
        'command: cmake --build build\ntime_seconds: 300\nnetwork: false' );
    assert.equal( readableArguments( 'not json' ), 'not json' );
}

test( 'a call\'s arguments read as written, each by its name, beside values that are not text', aCallsArgumentsReadAsWrittenBesideOnesThatAreNotText );

// Walk 15, 2026-11-29: who named the chat was not clear.
function aNameMilaGaveTheChatReadsAsMilas()
{
    const named = { name: 'name_chat', arguments: JSON.stringify( { title: 'Hello World Software' } ), result: 'Named this chat Hello World Software. Now write your reply.', isError: false };

    assert.equal( namedLine( named ), 'Mila named this chat “Hello World Software”' );
    assert.equal( namedLine( { ...named, result: null } ), null, 'not before it has named it' );
    assert.equal( namedLine( { ...named, result: 'This chat already has its name, so it was not changed.' } ), null );
    assert.equal( namedLine( { ...named, name: 'write_file' } ), null );
    assert.equal( namedLine( { ...named, arguments: JSON.stringify( { title: 'Ant Explorer Fix' } ), result: 'Named this chat Ant Explorer Fix 2.' } ),
        'Mila named this chat “Ant Explorer Fix 2”', 'the name the chat got, numbered when another chat had it' );
}

test( 'a name Mila gave the chat reads as Mila\'s, and only once it is given', aNameMilaGaveTheChatReadsAsMilas );
