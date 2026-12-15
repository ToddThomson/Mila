// Scenario 19: Mila proposes structure (AssistantInterface.md 5.4 and 6). Scenario 16's workspace. Asked to load CSV files
// into DuckDB, Mila sees work that goes on beyond one sitting and asks, in its own words, whether to make a project for it;
// the person's yes, in whatever words, has Mila call make_project, which makes it at once, undone from the overview. No
// chat moves: the conversation turns to the project made (AssistantMasterSession.md 4.1).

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
            heard: agreed && asked.includes( 'CSV analytics' ),
            thought: 'They agreed to the project, so I make it, then go on with the loading.',
            name: 'make_project',
            summary: 'Making the project CSV analytics',
            arguments: { name: 'CSV analytics', purpose: 'Running analytics over a few GB of CSV files with DuckDB.' },
            offer: {
                kind: 'project',
                state: 'accepted',
                name: 'CSV analytics',
                purpose: 'Running analytics over a few GB of CSV files with DuckDB.'
            },
            result: 'Made the project CSV analytics, in the folder C:\\Users\\you\\Documents\\Mila\\CSV analytics, and you are '
                + 'working in it now. You can work on files in its folder and run commands there from your next call. Go on with '
                + 'what the user asked in this same reply.',
            answer: 'I\'ve made **CSV analytics** for this. Let\'s load your files.'
        },
        {
            heard: /\bquery\b|\bhow\b/i.test( request.text ),
            thought: 'A question about DuckDB itself; nothing to ask about.',
            answer: 'Query them as one table: `SELECT region, sum(total) FROM read_csv(\'data/*.csv\') GROUP BY region`.'
        },
        {
            heard: true,
            thought: 'Loading CSV into DuckDB follows on from their comparison of SQLite and DuckDB, work that goes on beyond '
                + 'one sitting, so I ask whether to make a project for it.',
            answer: 'DuckDB reads CSV directly: `SELECT * FROM read_csv(\'data/*.csv\')`. This follows on from your comparison of '
                + 'SQLite and DuckDB. Shall I make a project called **CSV analytics** for it?'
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
