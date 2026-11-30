// The Navigator's projects (Todd's walks 22 and 28, 2026-11-30): a project opened in this run joins the strip once, at
// its end; only the last project the person was in is kept, for a window that opens on it.

import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readLastProject, withProject } from '../views/navigator.js';

test( 'a project opened joins the strip at its end, once', () =>
{
    const opened = [ 'p-a' ];

    assert.deepEqual( withProject( opened, 'p-b' ), [ 'p-a', 'p-b' ] );
    assert.equal( withProject( opened, 'p-a' ), opened, 'already there, the strip is unchanged' );
    assert.equal( withProject( opened, null ), opened, 'outside a project nothing joins' );
} );

test( 'the last project comes back as kept, and none when storage refuses', () =>
{
    const kept = new Map( [ [ 'mila.navigator.last', 'p-b' ] ] );
    const storage = { getItem: ( key ) => kept.get( key ) ?? null, setItem: ( key, value ) => kept.set( key, value ) };
    const refusing = { getItem: () => { throw new Error( 'refused' ); }, setItem: () => { throw new Error( 'refused' ); } };

    assert.equal( readLastProject( storage ), 'p-b' );
    assert.equal( readLastProject( refusing ), null );
} );
