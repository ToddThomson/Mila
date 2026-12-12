// The frame's side of a reader (AssistantProjectApps.md 5, step 3): a classic script the page writes into a reader's
// document before the reader itself, as the kit is written into an app's. It offers one global, `defineReader`, says
// to the page when the reader is ready, and answers `reader/read` with what the reader made of the bytes, or why it
// could not. It checks the shape of what a reader returns; where the file came from is never the reader's to say.

( function ()
{
    'use strict';

    let defined = null;

    function post( message )
    {
        parent.postMessage( { jsonrpc: '2.0', ...message }, '*' );
    }

    const isRecord = ( value ) => value !== null && typeof value === 'object' && !Array.isArray( value );

    function timeOrNull( value )
    {
        if ( value === null || value === undefined )
            return null;

        const time = typeof value?.getTime === 'function' ? value.getTime() : Date.parse( value );

        return Number.isFinite( time ) ? new Date( time ).toISOString() : null;
    }

    /** What a reader returned, in the record's own shape, or a TypeError saying what was wrong with it. */
    function shaped( made )
    {
        if ( !isRecord( made ) )
            throw new TypeError( 'The reader returned no record.' );

        if ( typeof made.kind !== 'string' || !/^[a-z][a-z-]{0,39}$/.test( made.kind ) )
            throw new TypeError( 'The reader\'s kind is not a short lowercase word.' );

        if ( made.title !== undefined && typeof made.title !== 'string' )
            throw new TypeError( 'The reader\'s title is not text.' );

        if ( made.summary !== undefined && !isRecord( made.summary ) )
            throw new TypeError( 'The reader\'s summary is not an object.' );

        const when = isRecord( made.when ) ? { start: timeOrNull( made.when.start ), end: timeOrNull( made.when.end ) } : null;

        return {
            kind: made.kind,
            title: ( made.title ?? '' ).slice( 0, 300 ),
            when: when !== null && ( when.start !== null || when.end !== null ) ? when : null,
            summary: made.summary ?? {},
            content: made.content ?? null
        };
    }

    async function read( id, params )
    {
        try
        {
            if ( defined === null )
                throw new Error( 'No reader was defined in this frame.' );

            const bytes = params.bytes instanceof Uint8Array ? params.bytes : new Uint8Array( params.bytes ?? [] );
            const record = shaped( await defined.read( bytes, String( params.name ?? '' ) ) );

            post( { id, result: { record } } );
        }
        catch ( error )
        {
            post( { id, result: { problem: String( error?.message ?? error ).slice( 0, 500 ) } } );
        }
    }

    addEventListener( 'message', ( event ) =>
    {
        const message = event.data;

        if ( event.source !== parent || !isRecord( message ) || message.jsonrpc !== '2.0' || message.method !== 'reader/read' )
            return;

        read( message.id, isRecord( message.params ) ? message.params : {} );
    } );

    /** Called once, by the reader's own script: `{ name, version, read( bytes, name ) }`. */
    globalThis.defineReader = function defineReader( definition )
    {
        if ( defined !== null || !isRecord( definition ) || typeof definition.read !== 'function' )
            throw new TypeError( 'defineReader takes one { name, version, read( bytes, name ) }, once.' );

        defined = definition;
        post( { method: 'reader/ready', params: { name: String( definition.name ?? '' ), version: Number( definition.version ?? 0 ) } } );
    };

    // What every reader needs: the bytes as text, by the charset they name.
    globalThis.readerText = function readerText( bytes, charset = 'utf-8' )
    {
        let decoder;

        try
        {
            decoder = new TextDecoder( charset, { fatal: false } );
        }
        catch
        {
            decoder = new TextDecoder( 'utf-8', { fatal: false } );
        }

        return decoder.decode( bytes );
    };
} )();
