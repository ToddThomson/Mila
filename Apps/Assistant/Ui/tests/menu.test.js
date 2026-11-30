// The menu's definition (AssistantMenu.md 5): File, Edit, View and Help from what the window shows, File and Edit alone
// while the setup shows, and each label's access key.

import { test } from 'node:test';
import assert from 'node:assert/strict';
import { menuDefinition, accessKey } from '../menu.js';

const workspace = { setup: false, sidebar: true, files: false, filesHere: false };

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

test( 'while the setup shows, only File holding Exit, and Edit', () =>
{
    const menus = menuDefinition( { ...workspace, setup: true } );

    assert.deepEqual( menus.map( ( menu ) => menu.id ), [ 'file', 'edit' ] );
    assert.deepEqual( menus[ 0 ].items.map( ( entry ) => entry.id ), [ 'exit' ] );
    assert.equal( itemOf( menus, 'search' ), undefined, 'Search is the workspace\'s, not the setup\'s' );
} );

test( 'View checks the views that show, and Files is unavailable outside a project', () =>
{
    const outside = menuDefinition( workspace );

    assert.equal( itemOf( outside, 'sidebar' ).checked, true );
    assert.equal( itemOf( outside, 'files' ).checked, false );
    assert.equal( itemOf( outside, 'files' ).enabled, false );

    const inProject = menuDefinition( { ...workspace, sidebar: false, files: true, filesHere: true } );

    assert.equal( itemOf( inProject, 'sidebar' ).checked, false );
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
    assert.equal( itemOf( menus, 'sidebar' ).key, 'Ctrl+B' );
    assert.equal( itemOf( menus, 'files' ).key, 'Ctrl+Shift+E' );
    assert.equal( itemOf( menus, 'new-project' ).key, null, 'no key is made up for one that has none' );
} );

test( 'an access key is the letter after the ampersand, and a label without one has none', () =>
{
    assert.deepEqual( accessKey( 'E&xit' ), { text: 'Exit', key: 'x', at: 1 } );
    assert.deepEqual( accessKey( 'Plain' ), { text: 'Plain', key: null, at: -1 } );
} );
