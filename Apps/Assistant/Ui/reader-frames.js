// The page's side of reading a project's files into records (AssistantProjectApps.md 5, step 3): the session sends an
// original's bytes as `data.read`; the page runs its reader in a hidden frame on the project's own origin, held as an
// app is (4.5), and sends back `data.read_result` with what the reader made of it, or why it made nothing. A frame
// serves one reader for one project, one read at a time, and goes when it has been idle a while or a read ran too long.

import { composeReader, hostFile, readerNamed } from './readers/index.js';

// A reader is given this long for one file; past it, its frame goes, since it may be looping.
export const readMilliseconds = 10000;

// What a reader may give back, as JSON: a record's content is one person's file read, not an archive.
export const recordLimit = 16 * 1024 * 1024;

// A frame with nothing to read for this long is taken down.
export const idleMilliseconds = 15000;

const appScheme = 'mila-app';

function bytesOf( base64 )
{
    const text = atob( base64 );
    const bytes = new Uint8Array( text.length );

    for ( let index = 0; index < text.length; index = index + 1 )
        bytes[ index ] = text.charCodeAt( index );

    return bytes;
}

/**
 * @p holder keeps the frames, hidden; @p send sends the session a message; @p readText reads one of the page's files as
 * text; @p log says what went wrong, once, to the page's log; @p readerOf finds a reader by name, the shipped ones
 * unless a check gives its own.
 */
export function createReaderFrames( { holder, send, readText, log, readerOf = readerNamed } )
{
    const frames = new Map();
    const texts = new Map();
    let nextId = 1;

    function textOf( path )
    {
        if ( !texts.has( path ) )
            texts.set( path, readText( path ) );

        return texts.get( path );
    }

    function answer( request, outcome )
    {
        send( { type: 'data.read_result', id: request.id, project: request.project, path: request.path, ...outcome } );
    }

    function remove( frame )
    {
        clearTimeout( frame.idle );
        clearTimeout( frame.timer );
        frame.element.remove();
        frames.delete( frame.key );
    }

    function pump( frame )
    {
        if ( !frame.ready || frame.current !== null )
            return;

        const request = frame.queue.shift();

        if ( request === undefined )
        {
            clearTimeout( frame.idle );
            frame.idle = setTimeout( () => remove( frame ), idleMilliseconds );

            return;
        }

        clearTimeout( frame.idle );

        let bytes;

        try
        {
            bytes = bytesOf( request.bytes );
        }
        catch
        {
            answer( request, { problem: 'The file\'s bytes did not arrive whole.' } );
            pump( frame );

            return;
        }

        frame.current = { request, id: 'read-' + nextId };
        nextId = nextId + 1;
        frame.timer = setTimeout( () =>
        {
            const timedOut = frame.current.request;

            remove( frame );
            answer( timedOut, { problem: 'The reader took longer than ' + readMilliseconds / 1000 + ' seconds and was stopped.' } );
            restart( frame );
        }, readMilliseconds );
        frame.element.contentWindow?.postMessage( { jsonrpc: '2.0', id: frame.current.id, method: 'reader/read',
            params: { name: request.path.split( '/' ).pop(), bytes } }, frame.origin );
    }

    /** What was waiting on a frame that went goes to a new one. */
    function restart( frame )
    {
        for ( const request of frame.queue )
            read( request );
    }

    function onResult( frame, result )
    {
        const request = frame.current.request;

        clearTimeout( frame.timer );
        frame.current = null;

        if ( result === null || typeof result !== 'object' )
            answer( request, { problem: 'The reader gave back nothing.' } );
        else if ( typeof result.problem === 'string' )
            answer( request, { problem: result.problem } );
        else
        {
            const length = JSON.stringify( result.record ?? null ).length;

            if ( length > recordLimit )
                answer( request, { problem: 'What the reader made is ' + Math.round( length / 1048576 ) + ' MB, more than a record may hold.' } );
            else
                answer( request, { record: result.record } );
        }

        pump( frame );
    }

    function onMessage( event )
    {
        for ( const frame of frames.values() )
        {
            if ( event.source !== frame.element.contentWindow || event.origin !== frame.origin )
                continue;

            const data = event.data;

            if ( data === null || typeof data !== 'object' || data.jsonrpc !== '2.0' )
                return;

            if ( data.method === 'ui/notifications/sandbox-proxy-ready' )
                frame.element.contentWindow.postMessage( { jsonrpc: '2.0', method: 'ui/notifications/sandbox-resource-ready', params: { html: frame.html } }, frame.origin );
            else if ( data.method === 'reader/ready' )
            {
                frame.ready = true;
                pump( frame );
            }
            else if ( data.method === undefined && frame.current !== null && data.id === frame.current.id )
                onResult( frame, data.result );

            return;
        }
    }

    window.addEventListener( 'message', onMessage );

    async function open( request, reader )
    {
        const key = request.project + '\n' + reader.name;

        // A host of its own, so a site of its own: measured, readers on the project's own origin shared one process, and
        // one that looped stopped every other until its frame went. The app's origin is the project's alone too.
        const origin = appScheme + '://' + request.project + '-reader-' + reader.name;
        const frame = { key, origin, html: null, element: document.createElement( 'iframe' ), ready: false, queue: [ request ], current: null,
            idle: null, timer: null };

        frames.set( key, frame );

        try
        {
            const [ host, code ] = await Promise.all( [ textOf( hostFile ), textOf( reader.file ) ] );

            frame.html = composeReader( host, code );
        }
        catch ( error )
        {
            remove( frame );
            log( 'The ' + reader.name + ' reader could not be read: ' + error.message );

            for ( const waiting of frame.queue )
                answer( waiting, { problem: 'The reader could not be loaded.' } );

            return;
        }

        // As an app's: the proxy with scripts and its own origin, the reader inside it with scripts alone.
        frame.element.setAttribute( 'sandbox', 'allow-scripts allow-same-origin' );
        frame.element.title = 'A reader';
        frame.element.src = origin + '/proxy.html';
        holder.append( frame.element );
    }

    /** A `data.read` from the session: queued on its reader's frame for its project, which is made if there is none. */
    function read( request )
    {
        const reader = readerOf( request.reader );

        if ( reader === null )
        {
            answer( request, { problem: 'Mila Assistant has no reader called ' + request.reader + '.' } );

            return;
        }

        const key = request.project + '\n' + reader.name;
        const frame = frames.get( key );

        if ( frame === undefined )
        {
            open( request, reader );

            return;
        }

        frame.queue.push( request );
        pump( frame );
    }

    return { read, count: () => frames.size };
}
