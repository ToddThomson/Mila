// The readers Mila Assistant ships (AssistantProjectApps.md 5, step 3), and how one is written into a frame's
// document. No DOM here, so it is tested in Node; reader-frames.js runs them.

export const hostFile = 'readers/host.js';

/** Each shipped reader: its name and version (as its own file says them), the extensions it takes, and its file. */
export const readers = Object.freeze( [
    { name: 'ics', version: 1, extensions: [ 'ics' ], file: 'readers/ics.js' },
    { name: 'eml', version: 1, extensions: [ 'eml' ], file: 'readers/eml.js' },
    { name: 'csv', version: 1, extensions: [ 'csv' ], file: 'readers/csv.js' },
    { name: 'gpx', version: 1, extensions: [ 'gpx' ], file: 'readers/gpx.js' }
] );

/** What the session is told of the readers: enough to choose the files to read and to know a record is out of date. */
export function readersOffered()
{
    return readers.map( ( reader ) => ( { name: reader.name, version: reader.version, extensions: [ ...reader.extensions ] } ) );
}

export function readerNamed( name )
{
    return readers.find( ( reader ) => reader.name === name ) ?? null;
}

/** A reader's document: the host first, then the reader, both classic scripts; throws if either would end its element. */
export function composeReader( hostText, readerText )
{
    if ( /<\/script/i.test( hostText ) || /<\/script/i.test( readerText ) )
        throw new Error( 'A reader\'s text closes the element it is written into.' );

    return '<!doctype html><html><head><meta charset="utf-8"><script>' + hostText + '</script><script>' + readerText
        + '</script></head><body></body></html>';
}
