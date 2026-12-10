// A development run reloads the page when one of its files is saved (Todd, 2026-12-10: "We need to speed up UI work"),
// once a save's several writes have settled, and not for the page's tests or the mock session.

import { test } from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { reloadsPage, watchPage } from '../src/page-reload.js';

test( 'the files the page loads reload it, its tests and the mock do not', () =>
{
    for ( const file of [ 'app.js', 'styles.css', 'index.html', 'views\\workspace-explorer.js', 'views/places.js' ] )
        assert.equal( reloadsPage( file ), true, file );

    for ( const file of [ 'tests/state.test.js', 'mock\\session.js', 'package.json', 'views/notes.md', '', null ] )
        assert.equal( reloadsPage( file ), false, String( file ) );
} );

test( 'several writes of one save reload the page once', async () =>
{
    const root = fs.mkdtempSync( path.join( os.tmpdir(), 'mila-page-' ) );
    let reloads = 0;
    const stop = watchPage( root, () => { reloads += 1; }, 100 );

    try
    {
        for ( let write = 0; write < 3; write += 1 )
            fs.writeFileSync( path.join( root, 'app.js' ), 'export const write = ' + write + ';' );

        fs.writeFileSync( path.join( root, 'notes.md' ), 'not the page' );
        await new Promise( ( resolve ) => setTimeout( resolve, 600 ) );

        assert.equal( reloads, 1 );
    } finally {
        stop();
        fs.rmSync( root, { recursive: true, force: true } );
    }
} );
