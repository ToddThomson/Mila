// The sidebar's width and fold are kept in the window's storage, and a storage that refuses or is empty gives the
// defaults (AssistantInterface.md 4.10).

import { test } from 'node:test';
import assert from 'node:assert/strict';
import { clampSidebarWidth, readSidebarLayout, keepSidebarLayout, sidebarDefaultWidth } from '../views/sidebar-layout.js';

function memoryStorage()
{
    const kept = new Map();

    return {
        getItem: ( key ) => kept.has( key ) ? kept.get( key ) : null,
        setItem: ( key, value ) => kept.set( key, String( value ) )
    };
}

const refusing = {
    getItem: () => { throw new Error( 'refused' ); },
    setItem: () => { throw new Error( 'refused' ); }
};

test( 'a dragged width stays within the sidebar bounds', () =>
{
    assert.equal( clampSidebarWidth( 120 ), 200 );
    assert.equal( clampSidebarWidth( 312.6 ), 313 );
    assert.equal( clampSidebarWidth( 900 ), 400 );
    assert.equal( clampSidebarWidth( Number.NaN ), sidebarDefaultWidth );
} );

test( 'the width and the fold come back as they were kept', () =>
{
    const storage = memoryStorage();

    assert.deepEqual( readSidebarLayout( storage ), { width: sidebarDefaultWidth, folded: false, hidden: { projects: false, chats: false } } );

    keepSidebarLayout( storage, { width: 320, folded: true, hidden: { projects: false, chats: true } } );

    assert.deepEqual( readSidebarLayout( storage ), { width: 320, folded: true, hidden: { projects: false, chats: true } } );
} );

test( 'a storage that refuses gives the defaults, and keeping throws nothing', () =>
{
    const defaults = { width: sidebarDefaultWidth, folded: false, hidden: { projects: false, chats: false } };

    assert.deepEqual( readSidebarLayout( refusing ), defaults );
    assert.deepEqual( readSidebarLayout( null ), defaults );
    assert.doesNotThrow( () => keepSidebarLayout( refusing, { width: 300, folded: false, hidden: { projects: true, chats: false } } ) );
} );

test( 'a stored width out of bounds is brought within them', () =>
{
    const storage = memoryStorage();
    storage.setItem( 'mila.sidebar.width', '9000' );

    assert.equal( readSidebarLayout( storage ).width, 400 );
} );
