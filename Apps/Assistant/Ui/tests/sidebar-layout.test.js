// The sidebar's hidden lists are kept in the window's own storage, and a storage that refuses or is empty shows every
// list (AssistantInterface.md 4.1).

import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readSidebarHidden, keepSidebarHidden } from '../views/sidebar-layout.js';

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

test( 'the hidden lists come back as they were kept', () =>
{
    const storage = memoryStorage();

    assert.deepEqual( readSidebarHidden( storage ), { projects: false, chats: false } );

    keepSidebarHidden( storage, { projects: false, chats: true } );

    assert.deepEqual( readSidebarHidden( storage ), { projects: false, chats: true } );
} );

test( 'a storage that refuses shows every list, and keeping throws nothing', () =>
{
    assert.deepEqual( readSidebarHidden( refusing ), { projects: false, chats: false } );
    assert.deepEqual( readSidebarHidden( null ), { projects: false, chats: false } );
    assert.doesNotThrow( () => keepSidebarHidden( refusing, { projects: true, chats: false } ) );
} );
