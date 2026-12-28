// What the mock session holds before any scenario runs: the installed models, their facts, and a
// conversation store with something in every date group. Sizes and rates are plausible for a
// 12 GB card, not measurements. Only Gemma declares a display name, as a manifest written before
// the field leaves it out.

import { offersIn } from './offers.js';

// The licence the session carries beside it (License.md), and a digest standing for its own.
export const mockLicense = {
    sha256: 'mock-license-sha256',
    text: 'The MIT License (MIT)\n\n'
        + 'Copyright (c) 2021..2026 Todd J. Thomson\n\n'
        + 'Permission is hereby granted, free of charge, to any person obtaining a copy\n'
        + 'of this software and associated documentation files (the "Software"), to deal\n'
        + 'in the Software without restriction, including without limitation the rights\n'
        + 'to use, copy, modify, merge, publish, distribute, sublicense, and/or sell\n'
        + 'copies of the Software, and to permit persons to whom the Software is\n'
        + 'furnished to do so, subject to the following conditions:\n\n'
        + 'The above copyright notice and this permission notice shall be included in all\n'
        + 'copies or substantial portions of the Software.\n\n'
        + 'THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR\n'
        + 'IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,\n'
        + 'FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE\n'
        + 'AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER\n'
        + 'LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,\n'
        + 'OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE\n'
        + 'SOFTWARE.\n'
};

export const weatherTool = {
    name: 'get_weather',
    summary: 'Getting weather for {location}'
};

export const models = [
    {
        name: 'gemma-4-12b-it-fp4',
        display_name: 'Gemma 4 12B',
        size_bytes: 6800000000,
        quantization: 'fp4',
        family: 'gemma',
        context_length: 56320,
        thinking_capable: true,
        effort_levels: null,
        modalities: [ 'image', 'audio' ],
        published: { license: 'gemma', agentic: true, tools: true, planned_context: 131072 },
        sampling: { temperature: 1.0, top_k: 64, top_p: 0.95, presence_penalty: 0 }
    },
    {
        name: 'Llama-3.2-3B-Instruct-fp4',
        size_bytes: 3100000000,
        quantization: 'fp4',
        family: 'llama',
        context_length: 31744,
        thinking_capable: false,
        effort_levels: null,
        modalities: [],
        published: { license: 'llama3.2', agentic: false, tools: true, planned_context: 131072 },
        sampling: { temperature: 0.6, top_k: 0, top_p: 0.9, presence_penalty: 0 }
    },
    {
        name: 'Llama-3.1-8B-Instruct-fp4',
        size_bytes: 5400000000,
        quantization: 'fp4',
        family: 'llama',
        context_length: 40960,
        thinking_capable: false,
        effort_levels: null,
        modalities: [],
        published: { license: 'llama3.1', agentic: false, tools: true, planned_context: 98304 },
        sampling: { temperature: 0.6, top_k: 0, top_p: 0.9, presence_penalty: 0 }
    },
    {
        name: 'qwen3.8-27b-fp4',
        size_bytes: 14600000000,
        quantization: 'fp4',
        family: 'qwen',
        context_length: 16384,
        thinking_capable: true,
        effort_levels: [ 'xhigh', 'medium', 'low' ],
        effort_default: 'xhigh',
        modalities: [],
        published: { license: 'apache-2.0', agentic: true, tools: true, planned_context: null,
            why_not: 'Its weights need 14.6 GB and this GPU has 11.2 GB free.' },
        sampling: { temperature: 0.6, top_k: 20, top_p: 0.95, presence_penalty: 0 }
    }
];

/** The model the setup installs in scenarios 21 and 22 (AssistantOnboarding.md 4.4), and offered only by them. */
export const onboardingModel = {
    name: 'gemma-4-12b-it-q4_0',
    display_name: 'Gemma 4 12B',
    size_bytes: 7100000000,
    quantization: 'q4_0',
    family: 'gemma',
    context_length: 131072,
    thinking_capable: true,
    effort_levels: null,
    modalities: [ 'image', 'audio' ],
    published: { license: 'gemma', agentic: true, tools: true, onboarding: true, planned_context: 131072 },
    sampling: { temperature: 1.0, top_k: 64, top_p: 0.95, presence_penalty: 0 }
};

export function findModel( name )
{
    const folded = name.toLowerCase();

    return models.find( ( model ) => model.name.toLowerCase() === folded ) || null;
}

const hourMilliseconds = 60 * 60 * 1000;
const dayMilliseconds = 24 * hourMilliseconds;

function userMessage( content )
{
    return { role: 'user', content, thought: null, tool_calls: null, attachments: null, stats: null };
}

function assistantMessage( content, thought, stats )
{
    return { role: 'assistant', content, thought, tool_calls: null, attachments: null, stats };
}

function stats( prefillMs, tokensPerSecond, tokens, finish = 'stop' )
{
    return { prefill_ms: prefillMs, tokens_per_second: tokensPerSecond, tokens, rounds: 1, finish };
}

/** A file tool's call as the store keeps it: what its card showed, and its result. */
function fileCall( name, path, result )
{
    const verb = name === 'write_file' ? 'Writing ' : 'Editing ';

    return { call_id: 'call-' + path, name, summary: verb + path, arguments: JSON.stringify( { path } ),
        decision: 'allow_once', result, is_error: false };
}

/** A plan's call as the store keeps it: proposing the plan, or marking one of its steps. */
function planCall( name, args, summary, result )
{
    return { call_id: 'call-' + name + '-' + ( args.step ?? 'proposed' ) + '-' + ( args.status ?? '' ), name, summary,
        arguments: JSON.stringify( args ), decision: 'allow_once', result, is_error: false };
}

function assistantWithCalls( content, calls, replyStats )
{
    return { role: 'assistant', content, thought: null, tool_calls: calls, attachments: null, stats: replyStats };
}

/**
 * What a stored conversation reports of itself in `conversations.list`, as the session's summary does
 * (Assistant.ConversationSummary): how far its plan came, how its last reply began and ended, and the files its calls
 * wrote.
 */
/** The session's summary of a stored chat (Assistant.ConversationSummary): its plan, last reply, writes, kept replies and offers. */
export function summarizeConversation( conversation )
{
    const messages = Array.isArray( conversation.messages ) ? conversation.messages : [];
    const plan = Array.isArray( conversation.plan ) && conversation.plan.length > 0 ? conversation.plan : null;
    let progress = null;

    if ( plan !== null )
    {
        const finished = plan.filter( ( step ) => step.status === 'done' || step.status === 'skipped' ).length;
        const working = plan.find( ( step ) => step.status === 'in_progress' ) ?? plan.find( ( step ) => step.status === 'pending' );

        progress = { steps: plan.length, finished, current: working === undefined ? null : working.text };
    }

    const replies = messages.filter( ( message ) => message.role === 'assistant' );
    const last = replies.length === 0 ? null : replies[ replies.length - 1 ];
    const finish = last !== null && last.stats ? last.stats.finish ?? null : null;
    const line = last !== null && typeof last.content === 'string' ? last.content.replace( /\s+/g, ' ' ).trim().slice( 0, 160 ) : '';
    const replyStart = line.length > 0 ? line : null;
    let wrote = [];

    for ( const message of messages )
    {
        for ( const call of message.tool_calls ?? [] )
        {
            if ( ( call.name !== 'write_file' && call.name !== 'edit_file' ) || call.is_error || call.result === null )
                continue;

            const path = JSON.parse( call.arguments ).path;

            // The disk is the mock's to say: a seeded call names how its file stands now.
            const disk = call.mock_disk ?? ( call.written ? 'same' : null );

            wrote = wrote.filter( ( file ) => file.path !== path );
            wrote.push( { path, tool: call.name, time: call.time ?? null, disk } );
        }
    }

    // As Assistant.SetupSteps' outstandingIn: what the setup has still to accomplish, for its chat alone.
    const setup = Array.isArray( conversation.setup )
        ? conversation.setup.filter( ( objective ) => objective.status === 'pending' ).map( ( objective ) => objective.objective )
        : null;

    const steps = plan === null ? null : plan.filter( ( step ) => typeof step.text === 'string' )
        .map( ( step ) => ( { text: step.text, status: step.status ?? 'pending' } ) );

    return { progress, plan: steps, finish, reply_start: replyStart, wrote, offers: offersIn( messages ), setup,
        sessions: projectSessions( conversation, messages, progress ) };
}

/** As Assistant.ConversationSummary's: a chat joins each project it talked in, from its first message there. */
function projectSessions( conversation, messages, progress )
{
    const sessions = [];
    const joined = ( project ) =>
    {
        let session = sessions.find( ( candidate ) => candidate.project === project );

        if ( session === undefined )
        {
            session = { project, started: null, updated: null, wrote: [], commands: 0, app: false, plan: false };
            sessions.push( session );
        }

        return session;
    };

    for ( const message of messages )
    {
        if ( typeof message.focus === 'string' && message.focus.length > 0 )
            joined( message.focus );

        for ( const call of message.tool_calls ?? [] )
        {
            const ran = typeof call.result === 'string' && call.decision !== 'deny' && ( call.name === 'run_command' || !call.is_error );

            if ( typeof call.project !== 'string' || !ran )
                continue;

            const session = joined( call.project );

            if ( session.started === null )
                session.started = call.time ?? null;

            session.updated = call.time ?? null;
            session.commands += call.name === 'run_command' ? 1 : 0;
            session.app = session.app || call.name === 'write_app';
            session.plan = session.plan || call.name === 'make_plan' || call.name === 'update_step';

            if ( call.name === 'write_file' || call.name === 'edit_file' )
            {
                const path = JSON.parse( call.arguments ).path;

                session.wrote = session.wrote.filter( ( file ) => file.path !== path );
                session.wrote.push( { path, tool: call.name, time: call.time ?? null, disk: call.mock_disk ?? ( call.written ? 'same' : null ) } );
            }
        }
    }

    const kept = conversation.project_sessions ?? {};

    return sessions.map( ( { plan, ...session } ) => ( { ...session, progress: plan ? progress : null,
        summary: typeof kept[ session.project ]?.summary === 'string' ? kept[ session.project ].summary : null,
        summary_exposed: kept[ session.project ]?.exposed === true } ) );
}

const notReads = [ 'write_file', 'edit_file', 'write_app', 'make_plan', 'change_plan', 'update_step', 'request_folder',
    'open_place', 'make_project', 'change_project', 'name_chat', 'rename_chat', 'delete_from_workspace',
    'note_understanding', 'remember_about_user' ];

function readsOf( calls )
{
    const reads = calls.filter( ( call ) => typeof call.result === 'string' && !call.is_error && call.decision !== 'deny' && !notReads.includes( call.name ) )
        .map( ( call ) => ( { tool: call.name, what: call.summary ?? call.name, time: call.time ?? null, exposes: call.exposes ?? null } ) );

    return { read_before: reads.slice( -20 ), read_before_total: reads.length, exposed: reads.some( ( read ) => read.exposes === true ) };
}

/**
 * What the session's `creation.loaded` says of a file a chat wrote (Assistant.Creations), or null when the chat wrote no
 * such file; `files` holds the text of each file the mock pretends is on disk, by path.
 */
export function describeCreation( conversation, request, files )
{
    const messages = Array.isArray( conversation.messages ) ? conversation.messages : [];
    const chat = { conversation_id: conversation.id, title: conversation.title, project: conversation.project ?? null };

    if ( typeof request.path !== 'string' )
        return null;

    const before = [];
    const writes = [];
    let disk = null;

    for ( const message of messages )
    {
        for ( const call of message.tool_calls ?? [] )
        {
            const writesFile = ( call.name === 'write_file' || call.name === 'edit_file' ) && !call.is_error && call.result !== null;

            if ( writesFile && JSON.parse( call.arguments ).path === request.path )
            {
                writes.push( { call_id: call.call_id, tool: call.name, time: call.time ?? null, model: call.model ?? null,
                    step: call.step ?? null, sha256: call.written ? call.written.sha256 : null } );
                disk = call.mock_disk ?? ( call.written ? 'same' : null );
            }
            else if ( writes.length === 0 )
            {
                before.push( call );
            }
        }
    }

    if ( writes.length === 0 )
        return null;

    const folder = conversation.folder ?? null;
    const location = folder === null ? null : folder + '\\' + request.path.replace( /\//g, '\\' );
    const text = disk === 'missing' ? null : files[ request.path ] ?? null;
    const markdown = /\.(md|markdown)$/i.test( request.path );

    return {
        creation: { kind: 'file', ...chat, path: request.path, location, made: writes[ 0 ], writes, ...readsOf( before ) },
        content: text,
        content_kind: text === null ? null : markdown ? 'markdown' : 'text',
        disk
    };
}

/**
 * Scenario 17's work (AssistantInterface.md phase 8): the calculator chat's files written at known times in a plan's
 * step after Mila read the tests, one changed on disk since. Returns the files' text, by path.
 */
export function seedMade( conversations, now )
{
    const at = ( age ) => new Date( now - age ).toISOString();
    const calculator = conversations.find( ( conversation ) => conversation.id === 'conversation-6' );
    const record = ( sha256 ) => ( { location: null, sha256, size: 1, modified: 1 } );

    if ( calculator !== undefined )
    {
        // The reply that ran the plan, its last; its first proposed it.
        const reply = calculator.messages.filter( ( message ) => message.role === 'assistant' ).pop();
        const read = { call_id: 'call-read', name: 'read_file', summary: 'Reading tests/test_calc.py', arguments: JSON.stringify( { path: 'tests/test_calc.py' } ),
            decision: 'allow_once', result: 'def test_add(): ...', is_error: false, exposes: true, time: at( 5 * hourMilliseconds + 9 * 60000 ) };
        const parser = reply.tool_calls.find( ( call ) => call.name === 'write_file' && call.arguments.includes( 'test_parser' ) );
        const notes = reply.tool_calls.find( ( call ) => call.name === 'write_file' && call.arguments.includes( 'TESTING' ) );

        Object.assign( parser, { time: at( 5 * hourMilliseconds + 6 * 60000 ), model: 'gemma-4-12b-it-fp4',
            step: 'Move the parser cases into their own file', written: record( 'a1' ) } );
        Object.assign( notes, { time: at( 5 * hourMilliseconds + 2 * 60000 ), model: 'gemma-4-12b-it-fp4',
            step: 'Move the parser cases into their own file', written: record( 'b2' ), mock_disk: 'changed' } );
        // Mila read the tests in step 1, before marking it done.
        reply.tool_calls = [ read, ...reply.tool_calls ];
        reply.model = 'gemma-4-12b-it-fp4';
    }

    return {
        'tests/test_parser.py': 'from calc import parse\n\n\ndef test_numbers():\n    assert parse( "12" ) == 12\n\n\ndef test_sum():\n    assert parse( "1 + 2" ) == 3\n',
        'TESTING.md': '# Testing\n\n1. [Running the tests](#running-the-tests)\n2. [What each file covers](#what-each-file-covers)\n\n'
            + '## Running the tests\n\nRun the suite with `pytest`.\n\n'
            + '## What each file covers\n\n- `tests/test_parser.py`: the parser\n- `tests/test_calc.py`: the arithmetic\n\nYou added a note here after Mila wrote it.\n'
    };
}

/**
 * Seven stored conversations, one to three per date group, dated back from now so the groups hold whatever day the
 * page is opened on: questions, a build that edited a file, a plan stopped partway with files written, and research
 * whose reply was cut short, so the home screen has every section.
 */
export function seedConversations( now )
{
    const kvStats = stats( 204, 38.6, 312 );
    const lifetimeStats = stats( 118, 61.2, 268 );
    const kyotoStats = stats( 233, 37.9, 541 );
    const regexStats = stats( 590, 14.8, 402 );
    const attentionStats = stats( 61, 118.4, 236 );

    const seeds = [
        {
            id: 'conversation-1',
            title: 'Why does a KV cache make decoding faster?',
            model: 'gemma-4-12b-it-fp4',
            age: 2 * hourMilliseconds,
            messages: [
                userMessage( 'Why does a KV cache make decoding faster?' ),
                assistantMessage(
                    'Each new token attends to every earlier one. Without a cache, the model recomputes the keys and values for the whole sequence at every step, so the work per token grows with the length.\n\nA **KV cache** keeps the keys and values from earlier steps. Each decode step then computes them for one token and reads the rest from memory, which turns a quadratic cost into a linear one.',
                    'The user wants the intuition. Keys and values of past tokens do not change, so they can be stored.',
                    kvStats )
            ]
        },
        {
            id: 'conversation-2',
            title: 'Rust lifetimes in a struct that holds a slice',
            model: 'Llama-3.1-8B-Instruct-fp4',
            activity: 'build',
            folder: 'C:\\Users\\you\\Projects\\window',
            age: dayMilliseconds + 3 * hourMilliseconds,
            messages: [
                userMessage( 'How do I write a Rust struct that holds a slice of another struct\'s data?' ),
                assistantWithCalls(
                    'Give the struct a lifetime parameter and use it on the slice:\n\n```rust\nstruct Window<\'a> {\n    samples: &\'a [f32],\n}\n```\n\nThe compiler then checks that no `Window` outlives the data it borrows. I changed `src/window.rs` to match.',
                    [ fileCall( 'edit_file', 'src/window.rs', 'Edited src/window.rs.' ) ],
                    lifetimeStats )
            ]
        },
        {
            id: 'conversation-6',
            title: 'Tidy the calculator project\'s tests',
            model: 'gemma-4-12b-it-fp4',
            activity: 'tasks',
            folder: 'C:\\Users\\you\\Projects\\calc',
            age: 5 * hourMilliseconds,
            plan: calculatorPlan,
            messages: [
                userMessage( 'Tidy the calculator project\'s tests: group them, fill the gaps, make them pass.' ),
                // A plan agreed in words, then run a step at a time (AssistantInterface.md 7; MilaAssistant.md 3.1).
                assistantWithCalls( 'Here is the plan. Shall I start?',
                    [ planCall( 'make_plan', { steps: 'Read the tests and list what each covers\nMove the parser cases into their own file\n'
                        + 'Add cases for division by zero\nRun the suite and fix what fails\nSummarize the changes' }, 'Making a plan',
                    'The plan of 5 steps is shown to the user, each step pending.' ) ],
                    stats( 380, 37.0, 240, 'stop' ) ),
                userMessage( 'Yes' ),
                assistantWithCalls(
                    'The parser cases are in `tests/test_parser.py` now, and the suite\'s notes are in `TESTING.md`. Next is division by zero.',
                    [ planCall( 'update_step', { step: 1, status: 'done' }, 'Step 1: done', 'Step 1 is done; step 2 is now in progress; 1 of 5 steps are finished.' ),
                        fileCall( 'write_file', 'tests/test_parser.py', 'Wrote tests/test_parser.py.' ),
                        fileCall( 'write_file', 'TESTING.md', 'Wrote TESTING.md.' ),
                        planCall( 'update_step', { step: 2, status: 'done' }, 'Step 2: done', 'Step 2 is done; step 3 is now in progress; 2 of 5 steps are finished.' ) ],
                    stats( 410, 36.2, 1820, 'stop' ) )
            ]
        },
        {
            id: 'conversation-7',
            title: 'Compare SQLite and DuckDB for analytics',
            model: 'gemma-4-12b-it-fp4',
            activity: 'research',
            age: dayMilliseconds + 6 * hourMilliseconds,
            messages: [
                userMessage( 'Compare SQLite and DuckDB for running analytics over a few GB of CSV files.' ),
                assistantMessage(
                    'Both are embedded and need no server. **DuckDB** is columnar and vectorized, so scans and aggregates over wide tables run far faster; **SQLite** stores rows, which suits many small reads and writes. For a few GB of CSV',
                    null,
                    stats( 380, 37.0, 2048, 'length' ) )
            ]
        },
        {
            id: 'conversation-3',
            title: 'Plan a three-day trip to Kyoto',
            model: 'gemma-4-12b-it-fp4',
            age: 3 * dayMilliseconds,
            messages: [
                userMessage( 'Plan a three-day trip to Kyoto in November.' ),
                assistantMessage(
                    '**Day 1: Higashiyama.** Kiyomizu-dera early, then down through Sannenzaka to Gion.\n\n**Day 2: Arashiyama.** The bamboo grove at opening, Tenryu-ji, and the river in the afternoon.\n\n**Day 3: Fushimi Inari.** Start before eight; the upper trail is quiet and the maples are at their peak.',
                    'November means autumn leaves, so crowds are heavy. Early starts matter.',
                    kyotoStats )
            ]
        },
        {
            id: 'conversation-4',
            title: 'A regular expression for ISO 8601 dates',
            model: 'qwen3.8-27b-fp4',
            age: 5 * dayMilliseconds,
            messages: [
                userMessage( 'Give me a regular expression for ISO 8601 dates.' ),
                assistantMessage(
                    'For calendar dates alone:\n\n```\n^\\d{4}-(0[1-9]|1[0-2])-(0[1-9]|[12]\\d|3[01])$\n```\n\nIt does not check month lengths, so `2026-02-31` passes. Validate with a date library when that matters.',
                    'A full ISO 8601 grammar is large; the user probably wants YYYY-MM-DD.',
                    regexStats )
            ]
        },
        {
            id: 'conversation-5',
            title: 'Summarize "Attention Is All You Need"',
            model: 'Llama-3.2-3B-Instruct-fp4',
            age: 19 * dayMilliseconds,
            messages: [
                userMessage( 'Summarize "Attention Is All You Need" in three sentences.' ),
                assistantMessage(
                    'The paper introduces the Transformer, a sequence model built only from attention and feed-forward layers, with no recurrence. Multi-head self-attention lets every position look at every other in one step, which trains far faster in parallel. It set new results in machine translation and became the basis of today\'s language models.\n\nThe paper is at [arXiv 1706.03762](https://arxiv.org/abs/1706.03762).',
                    null,
                    attentionStats )
            ]
        }
    ];

    return seeds.map( ( seed ) => storedConversation( seed, now ) );
}

/**
 * The projects of a workspace that has grown some (AssistantInterface.md phase 4): each record as the session stores it,
 * which seeded chats are in which, and the events that put them there.
 */
export function seedProjects( now )
{
    const at = ( age ) => new Date( now - age ).toISOString();
    const made = ( id, name, age ) => ( { time: at( age ), who: 'you', kind: 'project.made', project: id, name } );
    const moved = ( conversation, name, project, age ) => ( { time: at( age ), who: 'you', kind: 'chat.moved', conversation, name, project, from: null } );

    const projects = [
        { v: 1, id: 'project-mock-calculator', name: 'Calculator app', purpose: 'A small calculator with a parser and its tests.',
            instructions: '', root: { path: 'C:\\Users\\you\\Projects\\calc', access: 'read_write' },
            created: at( 9 * dayMilliseconds ), updated: at( 6 * hourMilliseconds ),
            plan: { id: 'plan-mock-calculator', updated: at( 5 * hourMilliseconds ), conversation: 'conversation-6', steps: calculatorPlan,
                progress: { steps: 5, finished: 2, current: 'Add cases for division by zero' } } },
        { v: 1, id: 'project-mock-kyoto', name: 'Kyoto in November', purpose: 'Three days in Kyoto for the autumn leaves.',
            instructions: '', root: { path: 'C:\\Users\\you\\Documents\\Mila\\Kyoto in November', access: 'read_write', made: true },
            created: at( 4 * dayMilliseconds ), updated: at( 3 * dayMilliseconds ) },
        { v: 1, id: 'project-mock-llms', name: 'Local LLMs on 16 GB', purpose: '',
            instructions: '', root: { path: 'C:\\Users\\you\\Notes\\llms', access: 'read' },
            created: at( 12 * dayMilliseconds ), updated: at( 12 * dayMilliseconds ) }
    ];

    const placements = [
        [ 'conversation-6', 'project-mock-calculator' ],
        [ 'conversation-3', 'project-mock-kyoto' ],
        [ 'conversation-1', 'project-mock-llms' ]
    ];

    const events = [
        made( 'project-mock-llms', 'Local LLMs on 16 GB', 12 * dayMilliseconds ),
        made( 'project-mock-calculator', 'Calculator app', 9 * dayMilliseconds ),
        { time: at( 9 * dayMilliseconds - 60000 ), who: 'you', kind: 'project.folder_added', project: 'project-mock-calculator',
            path: 'C:\\Users\\you\\Projects\\calc', access: 'read_write' },
        made( 'project-mock-kyoto', 'Kyoto in November', 4 * dayMilliseconds ),
        moved( 'conversation-3', 'Plan a three-day trip to Kyoto', 'project-mock-kyoto', 3 * dayMilliseconds - 60000 ),
        moved( 'conversation-6', 'Tidy the calculator project\'s tests', 'project-mock-calculator', 6 * hourMilliseconds ),
        moved( 'conversation-1', 'Why does a KV cache make decoding faster?', 'project-mock-llms', hourMilliseconds )
    ];

    return { projects, placements, events };
}

/**
 * A project with an app (AssistantProjectApps.md 12, step 1): Running, made a month ago, whose app the mock holds by the
 * project's id.
 */
export function seedRunningProject( now )
{
    const at = ( age ) => new Date( now - age ).toISOString();
    const project = { v: 1, id: 'project-mock-running', name: 'Running', purpose: 'Training for a half marathon in March.',
        instructions: '', root: { path: 'C:\\Users\\you\\Documents\\Mila\\Running', access: 'read_write', made: true },
        created: at( 36 * dayMilliseconds ), updated: at( dayMilliseconds ) };
    const event = { time: at( 36 * dayMilliseconds ), who: 'you', kind: 'project.made', project: project.id, name: project.name };

    return { project, event };
}

/** The calculator project's plan, stopped partway in the chat that worked on it. */
export const calculatorPlan = [
    { text: 'Read the tests and list what each covers', status: 'done' },
    { text: 'Move the parser cases into their own file', status: 'done' },
    { text: 'Add cases for division by zero', status: 'in_progress' },
    { text: 'Run the suite and fix what fails', status: 'pending' },
    { text: 'Summarize the changes', status: 'pending' }
];

function storedConversation( seed, now )
{
    const updated = new Date( now - seed.age );
    const stamp = updated.toISOString();

    const activity = seed.activity === undefined ? 'ask' : seed.activity;
    const folder = seed.folder === undefined ? null : seed.folder;
    const plan = seed.plan === undefined ? null : seed.plan;

    return { id: seed.id, title: seed.title, model: seed.model, activity, folder, plan, created: stamp, updated: stamp, messages: seed.messages };
}

/**
 * Text cut into token-sized pieces, each carrying its leading whitespace, so a stream of them
 * arrives as a model's would: words in parts, punctuation on its own.
 */
export function splitIntoTokens( text )
{
    const pieces = text.match( /\s*[\p{L}\p{N}]{1,5}|\s*[^\s\p{L}\p{N}]|\s+/gu );

    return pieces === null ? [] : pieces;
}
