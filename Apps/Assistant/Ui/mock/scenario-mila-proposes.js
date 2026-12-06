// Scenario 19: Mila proposes structure (AssistantInterface.md 5.4 and 6). Scenario 16's workspace. Asked to load CSV files
// into DuckDB, Mila sees that this chat and the earlier comparison of SQLite and DuckDB are one piece of work and asks, in
// its own words, whether to gather them into a project; the person's yes, in whatever words, has Mila call make_project,
// which makes it at once, undone from the overview. Asked whether this chat belongs with the calculator, Mila asks
// the same way and moves it on a yes.

import { projectsWorkspace } from './scenario-projects.js';
import { streamSteps, tokenMilliseconds, tokensPerSecond } from './stream.js';

const toolCallTokens = 18;

const prompt = 'Help me load my CSV files into DuckDB';

const agreement = /\b(yes|yeah|sure|ok|okay|please|go ahead|sounds good|do it|that works)\b/i;

/** What Mila last asked in the open chat, from its stored reply. */
function lastAsked( context )
{
    const stored = context.conversations.get( context.conversationId );
    const messages = stored === undefined ? [] : stored.messages;
    const reply = [ ...messages ].reverse().find( ( message ) => message.role === 'assistant' );

    return reply === undefined ? '' : reply.content ?? '';
}

function routesFor( request, context )
{
    const asked = lastAsked( context );
    const agreed = agreement.test( request.text );

    return [
        {
            heard: agreed && asked.includes( 'Calculator app' ),
            thought: 'They agreed to move this chat into the calculator project.',
            name: 'move_to_project',
            summary: 'Moving this chat to Calculator app',
            arguments: { project: 'Calculator app' },
            offer: { kind: 'move', state: 'accepted', project: 'project-mock-calculator', name: 'Calculator app' },
            result: 'Moved this chat into the project Calculator app. Say so in a sentence, then go on with what the user asked '
                + 'for in this same reply.',
            answer: 'Done: this chat is in **Calculator app** now.'
        },
        {
            heard: agreed && asked.includes( 'CSV analytics' ),
            thought: 'They agreed to the project, so I make it with both chats, then go on with the loading.',
            name: 'make_project',
            summary: 'Making the project CSV analytics',
            arguments: { name: 'CSV analytics', purpose: 'Running analytics over a few GB of CSV files with DuckDB.',
                chats: [ 'Compare SQLite and DuckDB for analytics' ] },
            offer: {
                kind: 'project',
                state: 'accepted',
                name: 'CSV analytics',
                purpose: 'Running analytics over a few GB of CSV files with DuckDB.',
                chats: [ { id: 'conversation-7', title: 'Compare SQLite and DuckDB for analytics' } ]
            },
            result: 'Made the project CSV analytics, with its folder at C:\\Users\\you\\Documents\\Mila\\CSV analytics. When this '
                + 'reply ends, a new session starts in the project with the user\'s request, and the work is done there; this chat '
                + 'stays as it is. 1 earlier chat was moved into it. In a sentence or two, tell the user so, and end your reply: '
                + 'do not start the work in this chat.',
            answer: 'I\'ve made **CSV analytics**, with your earlier DuckDB chat in it. A new session starts there now, where I\'ll '
                + 'load your files.'
        },
        {
            heard: /\bquery\b|\bhow\b/i.test( request.text ),
            thought: 'A question about DuckDB itself; nothing to ask about.',
            answer: 'Query them as one table: `SELECT region, sum(total) FROM read_csv(\'data/*.csv\') GROUP BY region`.'
        },
        {
            heard: /\bcalculator\b|\bbelongs?\b|\bmove\b/i.test( request.text ),
            thought: 'This may belong with the calculator project. I ask before moving it.',
            answer: 'Shall I move this chat into **Calculator app**?'
        },
        {
            heard: true,
            thought: 'Loading CSV into DuckDB follows on from their comparison of SQLite and DuckDB. Those two chats are one '
                + 'piece of work, so I ask whether to gather them into a project.',
            answer: 'DuckDB reads CSV directly: `SELECT * FROM read_csv(\'data/*.csv\')`. This follows on from your comparison of '
                + 'SQLite and DuckDB. Shall I gather both chats into a project called **CSV analytics**?'
        }
    ];
}

function createReply( request, context )
{
    const route = routesFor( request, context ).find( ( candidate ) => candidate.heard );

    // As the session numbers them: a chat's call ids are its own.
    const callId = 'call-' + context.turnNumber;
    const firstThoughtSteps = streamSteps( route.thought, 1, 'thought' );

    if ( route.name === undefined )
    {
        const steps = streamSteps( route.answer, 1, 'answer' );
        const end = { type: 'turn.round_end', round: 1, prefill_ms: 180, tokens_per_second: tokensPerSecond(),
            tokens: firstThoughtSteps.length + steps.length, thought_tokens: firstThoughtSteps.length, finish: 'stop' };

        return [ { delay: 180, message: { type: 'turn.begin' } }, ...firstThoughtSteps, ...steps, { delay: tokenMilliseconds, message: end },
            { delay: 0, message: { type: 'turn.end', finish: 'stop', answer: route.answer } } ];
    }

    const answerSteps = streamSteps( route.answer, 2, 'answer' );

    const toolCall = { type: 'turn.tool_call', round: 1, call_id: callId, name: route.name, summary: route.summary,
        arguments: JSON.stringify( route.arguments ) };

    const firstRoundEnd = { type: 'turn.round_end', round: 1, prefill_ms: 180, tokens_per_second: tokensPerSecond(),
        tokens: firstThoughtSteps.length + toolCallTokens, thought_tokens: firstThoughtSteps.length, finish: 'tool_call' };

    const secondRoundEnd = { type: 'turn.round_end', round: 2, prefill_ms: 40, tokens_per_second: tokensPerSecond(),
        tokens: answerSteps.length, thought_tokens: 0, finish: 'stop' };

    // The person agreed in words before the call, so it runs unasked in a chat that has read nothing from outside (5.4).
    return [
        { delay: 180, message: { type: 'turn.begin' } },
        ...firstThoughtSteps,
        { delay: toolCallTokens * tokenMilliseconds, message: toolCall },
        { delay: 0, message: firstRoundEnd },
        { delay: 30, message: { type: 'turn.offer', call_id: callId, offer: route.offer } },
        { delay: 40, message: { type: 'turn.tool_result', call_id: callId, result: route.result, is_error: false } },
        ...answerSteps,
        { delay: tokenMilliseconds, message: secondRoundEnd },
        { delay: 0, message: { type: 'turn.end', finish: 'stop', answer: route.answer } }
    ];
}

export const milaProposes = {
    ...projectsWorkspace,
    number: 19,
    title: 'Mila proposes a project',
    prompt,
    createReply
};
