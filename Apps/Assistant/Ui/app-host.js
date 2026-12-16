// Mila's page as the host of a project's app (AssistantProjectApps.md 4.4, 4.5, 8): MCP Apps' messages from the app's
// proxy, each checked, answered or refused, and recorded. No DOM here, so the protocol is tested in Node; the view
// (views/project-app.js) owns the frame.

export const protocolVersion = '2026-01-26';

// MCP Apps' implementation-defined refusal, and JSON-RPC's own for a request that is not one and a method not known.
export const refusedCode = -32000;
export const invalidRequestCode = -32600;
export const unknownMethodCode = -32601;

// A message longer than this, as JSON, is refused unread: an app's messages are calls and small notices.
export const messageLimit = 1024 * 1024;

// The most of what an app reports that is kept: a line in the log, not the app's own record.
export const saidLimit = 2000;

// How long a teardown waits for the app to answer before its frame goes anyway.
export const teardownMilliseconds = 1000;

// What an app may ask of the page that is not offered yet, refused in words the app can show (AssistantProjectApps.md
// 12, step 6).
const notYetOffered = [ 'resources/read', 'resources/list', 'tools/list', 'ui/message', 'ui/open-link',
    'ui/request-display-mode' ];

// A tool's name is short: the data tools' names, or a refusal of anything longer.
const longestToolName = 200;

// What an app may tell Mila of what the person sees: a few lines and a small structure, not a copy of its data.
export const contextTextLimit = 2000;
export const contextStructureLimit = 8192;

/**
 * An app's `ui/update-model-context` read as `{text, structured}` (MCP Apps: text content blocks, and structured content),
 * or `{problem}` saying why it is refused.
 */
export function readModelContext( params )
{
    const content = params.content ?? [];
    const structured = params.structuredContent ?? null;

    if ( !Array.isArray( content ) || !content.every( ( block ) => block !== null && typeof block === 'object' && block.type === 'text' && typeof block.text === 'string' ) )
        return { problem: 'Invalid content format' };

    if ( structured !== null && ( typeof structured !== 'object' || Array.isArray( structured ) ) )
        return { problem: 'Invalid content format' };

    const text = content.map( ( block ) => block.text ).join( '\n' );

    if ( text.length > contextTextLimit || JSON.stringify( structured ).length > contextStructureLimit )
        return { problem: 'Context update denied: more than an app may tell Mila at once' };

    return { text, structured };
}

/**
 * MCP Apps' theme variables (its McpUiStyleVariableKey), each given the value of the page's own variable that means the
 * same, so an app draws in the window's colours and type. Those MCP Apps has that the page has no word for are left out.
 */
export const themeVariables = {
    '--color-background-primary': '--surface',
    '--color-background-secondary': '--ground',
    '--color-background-tertiary': '--sunk',
    '--color-background-inverse': '--fg',
    '--color-background-info': '--accent-soft',
    '--color-background-danger': '--error-soft',
    '--color-background-warning': '--attention-soft',
    '--color-text-primary': '--fg',
    '--color-text-secondary': '--muted',
    '--color-text-tertiary': '--faint-text',
    '--color-text-inverse': '--bg',
    '--color-text-info': '--accent',
    '--color-text-danger': '--error',
    '--color-text-success': '--git-new',
    '--color-text-warning': '--attention',
    '--color-border-primary': '--rule',
    '--color-border-danger': '--error-rule',
    '--color-ring-primary': '--accent-2',
    '--font-sans': '--sans',
    '--font-mono': '--mono'
};

/** The theme variables as values, read from the page by @p readVariable (a page variable's name to its value). */
export function themeValues( readVariable )
{
    const values = {};

    for ( const [ name, pageName ] of Object.entries( themeVariables ) )
    {
        const value = readVariable( pageName );

        if ( typeof value === 'string' && value.trim().length > 0 )
            values[ name ] = value.trim();
    }

    return values;
}

/** MCP Apps' host context for the app: the window's theme, its size, and where the person is. */
export function hostContext( { theme, variables, width, height, locale, timeZone } )
{
    return {
        theme,
        styles: { variables },
        displayMode: 'inline',
        availableDisplayModes: [ 'inline' ],
        containerDimensions: { width, height },
        locale,
        timeZone,
        platform: 'desktop'
    };
}

const isIdentifier = ( value ) => ( typeof value === 'string' && value.length > 0 && value.length <= 200 )
    || ( Number.isSafeInteger( value ) );
const isParams = ( value ) => value === undefined || ( value !== null && typeof value === 'object' );

/**
 * A message from the app's proxy read as JSON-RPC 2.0: `{kind, id, method, params, result, error}`, `kind` one of
 * `request`, `notification` or `response`, or `{problem}` saying why it is not one.
 */
export function readMessage( data )
{
    if ( data === null || typeof data !== 'object' || Array.isArray( data ) )
        return { problem: 'not a JSON-RPC message' };

    let length = 0;

    try
    {
        length = JSON.stringify( data ).length;
    }
    catch
    {
        return { problem: 'not JSON' };
    }

    if ( length > messageLimit )
        return { problem: 'longer than ' + messageLimit + ' characters' };

    if ( data.jsonrpc !== '2.0' )
        return { problem: 'not JSON-RPC 2.0' };

    const hasId = Object.hasOwn( data, 'id' );
    const hasMethod = Object.hasOwn( data, 'method' );

    if ( hasMethod )
    {
        if ( typeof data.method !== 'string' || data.method.length === 0 || data.method.length > 200 )
            return { problem: 'a method that is not a name' };

        if ( !isParams( data.params ) )
            return { problem: 'params that are not an object' };

        if ( !hasId )
            return { kind: 'notification', method: data.method, params: data.params ?? {} };

        if ( !isIdentifier( data.id ) )
            return { problem: 'an id that is not a string or a number' };

        return { kind: 'request', id: data.id, method: data.method, params: data.params ?? {} };
    }

    if ( !hasId || !isIdentifier( data.id ) )
        return { problem: 'neither a request, a notification nor a response' };

    const hasResult = Object.hasOwn( data, 'result' );
    const hasError = Object.hasOwn( data, 'error' );

    if ( hasResult === hasError )
        return { problem: 'a response with both or neither of result and error' };

    return { kind: 'response', id: data.id, result: data.result, error: data.error };
}

/**
 * One app's conversation with the page, from the proxy's first word to its teardown.
 *
 * @p post sends a message to the proxy; @p record is told of each message in and out, `{direction, method, problem}`,
 * and of what the app reports, `{direction, method, level, said}`; @p onModelContext is given what the app tells Mila
 * the person sees, `{text, structured}`, each replacing the last; @p onRunning is called once the app says it is
 * initialized, when the page may show it a page;
 * @p context gives the host context when the app asks; @p html is the app's document; @p version is Mila Assistant's,
 * told to the app as MCP Apps' hostInfo; @p onToolCall is given a `tools/call`'s name and arguments and resolves with
 * `{result}` or `{problem}`, the session's answer (AssistantProjectApps.md 4.4), or is null when the page offers the
 * app no tools. The page sends the app nothing of its own until the app says it is initialized, as MCP Apps requires.
 */
export function createAppHost( { html, post, record, context, version = '', schedule = setTimeout, cancel = clearTimeout,
    onModelContext = () => {}, onRunning = () => {}, onToolCall = null } )
{
    const hostInfo = { name: 'Mila Assistant', version };
    let phase = 'waiting';
    let nextId = 1;
    const pending = new Map();
    let size = null;

    function send( message, method )
    {
        record( { direction: 'out', method } );
        post( { jsonrpc: '2.0', ...message } );
    }

    function answer( id, result, method )
    {
        send( { id, result }, method );
    }

    function refuse( id, code, text, method )
    {
        record( { direction: 'out', method, problem: text } );
        post( { jsonrpc: '2.0', id, error: { code, message: text } } );
    }

    /**
     * A data tool asked for, once the app has been answered its hello: the app draws from its records before it says it
     * is initialized. The session's answer goes back as MCP's tool result, its JSON as text as well, as MCP asks of a
     * tool with structured content; a refusal is a result marked as an error, which the app can show.
     */
    function callTool( message )
    {
        const name = message.params.name;
        const given = message.params.arguments ?? {};

        if ( phase !== 'initializing' && phase !== 'running' )
        {
            refuse( message.id, invalidRequestCode, 'Not initialized.', message.method );

            return;
        }

        if ( typeof name !== 'string' || name.length === 0 || name.length > longestToolName || given === null || typeof given !== 'object' || Array.isArray( given ) )
        {
            refuse( message.id, invalidRequestCode, 'tools/call takes a tool\'s name and an object of its arguments.', message.method );

            return;
        }

        Promise.resolve( onToolCall( name, given ) ).then( ( outcome ) =>
        {
            if ( phase === 'gone' )
                return;

            if ( typeof outcome?.problem === 'string' )
            {
                record( { direction: 'out', method: message.method, problem: outcome.problem } );
                post( { jsonrpc: '2.0', id: message.id, result: { content: [ { type: 'text', text: outcome.problem } ], isError: true } } );

                return;
            }

            const result = outcome?.result ?? null;
            const structured = result !== null && typeof result === 'object' && !Array.isArray( result );

            answer( message.id, { content: [ { type: 'text', text: JSON.stringify( result ) } ], ...( structured ? { structuredContent: result } : {} ) },
                message.method );
        } );
    }

    function onRequest( message )
    {
        if ( message.method === 'ui/initialize' )
        {
            if ( phase !== 'loaded' )
            {
                refuse( message.id, invalidRequestCode, 'Already initialized.', message.method );

                return;
            }

            phase = 'initializing';
            answer( message.id, { protocolVersion, hostInfo, hostCapabilities: {}, hostContext: context() }, message.method );

            return;
        }

        if ( message.method === 'ping' )
        {
            answer( message.id, {}, message.method );

            return;
        }

        if ( message.method === 'ui/update-model-context' )
        {
            const read = readModelContext( message.params );

            if ( read.problem !== undefined )
            {
                refuse( message.id, refusedCode, read.problem, message.method );

                return;
            }

            answer( message.id, {}, message.method );
            onModelContext( read );

            return;
        }

        if ( message.method === 'tools/call' && onToolCall !== null )
        {
            callTool( message );

            return;
        }

        if ( notYetOffered.includes( message.method ) || message.method === 'tools/call' )
        {
            refuse( message.id, refusedCode, 'Mila does not offer this to an app yet.', message.method );

            return;
        }

        refuse( message.id, unknownMethodCode, 'No such method.', message.method );
    }

    function onNotification( message )
    {
        if ( message.method === 'ui/notifications/sandbox-proxy-ready' )
        {
            if ( phase !== 'waiting' )
                return;

            phase = 'loaded';
            send( { method: 'ui/notifications/sandbox-resource-ready', params: { html } }, 'ui/notifications/sandbox-resource-ready' );

            return;
        }

        if ( message.method === 'ui/notifications/initialized' && phase === 'initializing' )
        {
            phase = 'running';
            onRunning();

            return;
        }

        // MCP's log message: how an app tells the page what went wrong in it, the kit's own way of reporting.
        if ( message.method === 'notifications/message' )
        {
            const data = message.params.data;
            const said = typeof data === 'string' ? data : JSON.stringify( data ) ?? '';

            record( { direction: 'in', method: message.method, level: String( message.params.level ?? 'info' ), logger: String( message.params.logger ?? '' ),
                said: said.slice( 0, saidLimit ) } );

            return;
        }

        if ( message.method === 'ui/notifications/size-changed' )
        {
            const width = message.params.width;
            const height = message.params.height;

            if ( Number.isFinite( width ) && Number.isFinite( height ) )
                size = { width, height };
        }
    }

    function onResponse( message )
    {
        const waiting = pending.get( message.id );

        if ( waiting === undefined )
            return;

        pending.delete( message.id );
        waiting( message );
    }

    /** A message from the proxy: checked, recorded, and answered where it asks. */
    function receive( data )
    {
        const message = readMessage( data );

        if ( message.problem !== undefined )
        {
            record( { direction: 'in', method: null, problem: message.problem } );

            if ( data !== null && typeof data === 'object' && isIdentifier( data.id ) && typeof data.method === 'string' )
                refuse( data.id, invalidRequestCode, 'Refused: ' + message.problem + '.', null );

            return;
        }

        record( { direction: 'in', method: message.method ?? null } );

        // A teardown's answer is the one message read from an app that is going.
        if ( phase === 'gone' && message.kind !== 'response' )
            return;

        if ( message.kind === 'request' )
            onRequest( message );
        else if ( message.kind === 'notification' )
            onNotification( message );
        else
            onResponse( message );
    }

    /** The window's theme or the frame's size changed: told to an app that is running, as a part of its context. */
    function contextChanged( change )
    {
        if ( phase === 'running' )
            send( { method: 'ui/notifications/host-context-changed', params: change }, 'ui/notifications/host-context-changed' );
    }

    /**
     * The app is told it is going and given a moment to answer, as MCP Apps asks; it goes whether it answers or not.
     * Resolves with whether it answered.
     */
    function teardown( reason )
    {
        const running = phase === 'running';

        phase = 'gone';

        if ( !running )
            return Promise.resolve( false );

        const id = 'teardown-' + nextId;

        nextId = nextId + 1;

        return new Promise( ( resolve ) =>
        {
            const timer = schedule( () =>
            {
                pending.delete( id );
                resolve( false );
            }, teardownMilliseconds );

            pending.set( id, () =>
            {
                cancel( timer );
                resolve( true );
            } );
            send( { id, method: 'ui/resource-teardown', params: { reason } }, 'ui/resource-teardown' );
        } );
    }

    /** Mila shows the app a page, `{page, params}`, as a tool's input (AssistantProjectApps.md 4.7); only to an app running. */
    function show( given )
    {
        if ( phase === 'running' )
            send( { method: 'ui/notifications/tool-input', params: { arguments: given } }, 'ui/notifications/tool-input' );
    }

    return {
        receive,
        contextChanged,
        show,
        teardown,
        phase: () => phase,
        size: () => size
    };
}
