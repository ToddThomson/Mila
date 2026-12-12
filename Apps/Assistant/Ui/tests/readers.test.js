// The readers Mila Assistant ships (AssistantProjectApps.md 5, step 3): the list the session is told matches each
// reader's own file, and a reader's document is written whole. What each reader makes of a file is checked in Electron,
// where the frame and its parsers are real (npm run test:readers in Apps/Assistant/Window).

import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';

import { readers, readersOffered, readerNamed, composeReader, hostFile } from '../readers/index.js';

const fileText = ( path ) => readFileSync( new URL( '../' + path, import.meta.url ), 'utf8' );

test( 'each listed reader is the file it names, by its own name and version', () =>
{
    for ( const reader of readers )
    {
        const text = fileText( reader.file );

        assert.match( text, new RegExp( 'name: \'' + reader.name + '\'' ), reader.file );
        assert.match( text, new RegExp( 'version: ' + reader.version + ',' ), reader.file );
        assert.match( text, /^defineReader\( \{/m, reader.file );
    }
} );

test( 'the session is told every reader\'s name, version and extensions, and a copy it cannot change the list through', () =>
{
    const offered = readersOffered();

    assert.deepEqual( offered.map( ( reader ) => reader.name ), [ 'ics', 'eml', 'csv', 'gpx' ] );
    offered[ 0 ].extensions.push( 'exe' );
    assert.deepEqual( readerNamed( 'ics' ).extensions, [ 'ics' ] );
    assert.equal( readerNamed( 'heic' ), null );
} );

test( 'a reader\'s document holds the host and then the reader, and refuses text that would end its element', () =>
{
    const html = composeReader( fileText( hostFile ), fileText( readerNamed( 'csv' ).file ) );

    assert.ok( html.indexOf( 'globalThis.defineReader' ) < html.indexOf( 'defineReader( {' ) );
    assert.throws( () => composeReader( 'x', 'y = "</script>"' ) );
    assert.throws( () => composeReader( '</SCRIPT>', 'y' ) );
} );
