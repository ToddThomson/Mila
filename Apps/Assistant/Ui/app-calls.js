// A project's app's calls on its data tools, relayed to the session (AssistantProjectApps.md 4.4, step 3b): `app.call`
// `{id, project, tool, arguments}` out, `app.result` `{id, result}` or `{id, problem}` back. No DOM, so it is tested in
// Node.

// How long a call waits for the session before the app is told it was not answered.
export const appCallMilliseconds = 30000;

/**
 * @p send gives a message to the session. Returns `call( project, tool, args, tools )`, resolving with `{result}` or
 * `{problem}`, and `received( message )`, which takes an `app.result` and says whether it answered a call. `tools` is
 * given only for a version being checked, whose app.json is not written yet: the tools it would name.
 */
export function createAppCalls( { send, schedule = setTimeout, cancel = clearTimeout } )
{
    let next = 1;
    const pending = new Map();

    function call( project, tool, args, tools )
    {
        const id = 'call-' + next;

        next = next + 1;

        return new Promise( ( resolve ) =>
        {
            const timer = schedule( () =>
            {
                pending.delete( id );
                resolve( { problem: 'Mila did not answer in time.' } );
            }, appCallMilliseconds );

            pending.set( id, ( outcome ) =>
            {
                cancel( timer );
                resolve( outcome );
            } );
            send( { type: 'app.call', id, project, tool, arguments: args, ...( Array.isArray( tools ) ? { tools } : {} ) } );
        } );
    }

    function received( message )
    {
        const waiting = pending.get( message.id );

        if ( waiting === undefined )
            return false;

        pending.delete( message.id );
        waiting( typeof message.problem === 'string' ? { problem: message.problem } : { result: message.result ?? null } );

        return true;
    }

    return { call, received };
}
