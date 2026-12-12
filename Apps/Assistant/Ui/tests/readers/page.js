// The readers' checks' page (npm run test:readers in Apps/Assistant/Window): the real reader frames, given each sample
// file as the session would give it, and two hostile readers; it keeps a heartbeat while they run and reports every
// answer to the checks' main process.

import { createReaderFrames } from '../../reader-frames.js';
import { readerNamed } from '../../readers/index.js';

const hostile = {
    loop: { name: 'loop', version: 1, extensions: [], file: 'tests/readers/hostile/loop.js' },
    reach: { name: 'reach', version: 1, extensions: [], file: 'tests/readers/hostile/reach.js' }
};

const answers = {};
let longestGap = 0;

// What has been answered so far, read by the checks' main process when they time out.
window.readerChecksSoFar = () => JSON.stringify( Object.keys( answers ) );

window.readerChecks.onStart( ( { files } ) =>
{
    const holder = document.createElement( 'div' );

    holder.hidden = true;
    document.body.append( holder );

    let last = performance.now();
    const beat = setInterval( () =>
    {
        const now = performance.now();

        longestGap = Math.max( longestGap, now - last - 50 );
        last = now;
    }, 50 );

    const frames = createReaderFrames( {
        holder,
        send: ( message ) =>
        {
            answers[ message.id ] = message;

            if ( Object.keys( answers ).length === files.length )
            {
                clearInterval( beat );
                window.readerChecks.finished( { answers, longestGap: Math.round( longestGap ), frames: frames.count() } );
            }
        },
        readText: ( path ) => fetch( '/' + path ).then( ( response ) => response.text() ),
        log: ( text ) => console.warn( text ),
        readerOf: ( name ) => hostile[ name ] ?? readerNamed( name )
    } );

    for ( const file of files )
        frames.read( { type: 'data.read', id: file.id, project: 'project-check-readers', path: file.name, reader: file.reader, bytes: file.bytes } );
} );
