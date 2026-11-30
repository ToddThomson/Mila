// The menu's definition (AssistantMenu.md 5): File, Edit, View and Help from what the window shows, File and Edit alone
// while the setup shows, and each label's access key.

import { test } from 'node:test';
import assert from 'node:assert/strict';
import { menuDefinition, accessKey } from '../menu.js';

const recent = { projects: [ { id: 'p-hello', name: 'Hello World' } ], chats: [ { id: 'c-a', name: 'Greetings' }, { id: 'c-b', name: 'Tom & Jerry' } ] };
const workspace = { setup: false, files: false, filesHere: false, recent };

function itemOf( menus, id )
{
    for ( const menu of menus )
    {
        const found = menu.items.find( ( entry ) => entry.id === id );

        if ( found !== undefined )
            return found;
    }

    return undefined;
}

test( 'the menu is File, Edit, View and Help, each with its access key', () =>
{
    const menus = menuDefinition( workspace );

    assert.deepEqual( menus.map( ( menu ) => accessKey( menu.label ).text ), [ 'File', 'Edit', 'View', 'Help' ] );
    assert.deepEqual( menus.map( ( menu ) => accessKey( menu.label ).key ), [ 'f', 'e', 'v', 'h' ] );
} );

test( 'within a menu no two items share an access key, so a letter chooses one item', () =>
{
    for ( const shown of [ workspace, { ...workspace, setup: true } ] )
    {
        for ( const menu of menuDefinition( shown ) )
        {
            const keys = menu.items.filter( ( entry ) => !entry.separator ).map( ( entry ) => accessKey( entry.label ).key );

            assert.ok( keys.every( ( key ) => key !== null ), menu.id );
            assert.equal( new Set( keys ).size, keys.length, menu.id );
        }
    }
} );

test( 'while the setup shows, there is no menu', () =>
{
    assert.deepEqual( menuDefinition( { ...workspace, setup: true } ), [] );
} );

test( 'View checks the project\'s panel while it shows, and it is unavailable outside a project', () =>
{
    const outside = menuDefinition( workspace );

    assert.equal( itemOf( outside, 'sidebar' ), undefined, 'the Navigator replaced the sidebar' );
    assert.equal( itemOf( outside, 'files' ).checked, false );
    assert.equal( itemOf( outside, 'files' ).enabled, false );

    const inProject = menuDefinition( { ...workspace, files: true, filesHere: true } );

    assert.equal( itemOf( inProject, 'files' ).checked, true );
    assert.equal( itemOf( inProject, 'files' ).enabled, true );
    assert.equal( itemOf( inProject, 'new-chat' ).checked, null, 'a command is not a check box' );
} );

test( 'each item shows the key that already does it', () =>
{
    const menus = menuDefinition( workspace );

    assert.equal( itemOf( menus, 'new-chat' ).key, 'Ctrl+N' );
    assert.equal( itemOf( menus, 'settings' ).key, 'Ctrl+,' );
    assert.equal( itemOf( menus, 'search' ).key, 'Ctrl+K' );
    assert.equal( itemOf( menus, 'files' ).key, 'Ctrl+Shift+E' );
    assert.equal( itemOf( menus, 'new-project' ).key, null, 'no key is made up for one that has none' );
} );

test( 'File lists the recent projects, then the recent chats, each numbered, a name\'s own ampersand kept', () =>
{
    const file = menuDefinition( workspace )[ 0 ].items.filter( ( entry ) => !entry.separator );
    const listed = file.filter( ( entry ) => entry.id.startsWith( 'recent-' ) );

    assert.deepEqual( listed.map( ( entry ) => entry.id ), [ 'recent-project:p-hello', 'recent-chat:c-a', 'recent-chat:c-b' ] );
    assert.deepEqual( listed.map( ( entry ) => accessKey( entry.label ) ),
        [ { text: '1 Hello World', key: '1', at: 0 }, { text: '2 Greetings', key: '2', at: 0 }, { text: '3 Tom & Jerry', key: '3', at: 0 } ] );

    const none = menuDefinition( { ...workspace, recent: { projects: [], chats: [] } } )[ 0 ].items;

    assert.equal( none.some( ( entry ) => entry.id?.startsWith( 'recent-' ) ), false );
} );

test( 'an access key is the letter after the ampersand, and a label without one has none', () =>
{
    assert.deepEqual( accessKey( 'E&xit' ), { text: 'Exit', key: 'x', at: 1 } );
    assert.deepEqual( accessKey( 'Plain' ), { text: 'Plain', key: null, at: -1 } );
} );
