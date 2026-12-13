// The app checks' checks' page (npm run test:checks in Apps/Assistant/Window): the real check frames given versions of an
// app as the session would give them -- one that draws, one that does not parse, one that throws, one that never starts
// and one that loops -- with a heartbeat kept while they run; every answer is reported to the checks' main process.

import { createAppChecks } from '../../app-checks.js';
import { loadKit } from '../../app-kit/compose.js';

const answers = {};
let longestGap = 0;

window.appChecksSoFar = () => JSON.stringify( Object.keys( answers ) );

const app = ( script ) => '<!doctype html><html lang="en"><head><meta charset="utf-8"><title>A</title></head><body><script>' + script + '<\/script></body></html>';

const versions = {
    draws: app( "kit.start( { name: 'A', version: 1 }, async ( root ) => { const listed = await kit.call( 'list_records', {} ); root.append( kit.note( listed.records.length + ' records' ) ); } );" ),
    'does-not-parse': app( "kit.start( { name: 'A', version: 1 }, ( root ) => { root.append( kit.note( 'x' ) ) ); } );" ),
    throws: app( "kit.start( { name: 'A', version: 1 }, ( root ) => { root.append( kit.note( rows.length ) ); } );" ),
    'never-starts': app( "document.body.append( 'no kit here' );" ),
    loops: app( "kit.start( { name: 'A', version: 1 }, () => { while ( true ) {} } );" )
};

window.appChecks.onStart( () =>
{
    const holder = document.createElement( 'div' );

    holder.style.cssText = 'position: fixed; left: -10000px; top: 0; width: 800px; height: 600px; overflow: hidden;';
    document.body.append( holder );

    let last = performance.now();
    const beat = setInterval( () =>
    {
        const now = performance.now();

        longestGap = Math.max( longestGap, now - last - 50 );
        last = now;
    }, 50 );

    const checks = createAppChecks( {
        holder,
        send: ( message ) =>
        {
            answers[ message.id ] = message.problems;

            if ( Object.keys( answers ).length === Object.keys( versions ).length )
            {
                clearInterval( beat );
                window.appChecks.finished( { answers, longestGap: Math.round( longestGap ), left: holder.children.length } );
            }
        },
        appCalls: { call: () => Promise.resolve( { result: { records: [ {}, {} ], more: 0 } } ) },
        kit: () => loadKit( ( path ) => fetch( '/' + path ).then( ( response ) => response.text() ) ),
        context: ( width, height ) => ( { theme: 'light', locale: 'en-US', timeZone: 'UTC', containerDimensions: { width, height } } ),
        version: 'checks'
    } );

    // Each its own project, so each its own origin, as two projects' changes would be.
    for ( const [ name, html ] of Object.entries( versions ) )
        checks.check( { type: 'app.check', id: name, project: 'project-check-' + name, app: { name: 'A', html, kit: 1 }, tools: [ 'list_records' ] } );
} );
