// The window's two dock sites (AssistantProjects.md 5): views move between them, each site's width stays within the
// bounds of the views in it, and the layout is kept in the window's own storage, the defaults when it cannot be read.

import { test } from 'node:test';
import assert from 'node:assert/strict';
import { defaultDockLayout, readDockLayout, keepDockLayout, moveView, siteViews, clampSiteWidth, clampSplit, siteWidest,
    withoutView } from '../views/dock-layout.js';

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

test( 'the sidebar starts on the left and the explorer on the right', () =>
{
    const layout = defaultDockLayout();

    assert.deepEqual( siteViews( layout, 'left' ), [ 'sidebar' ] );
    assert.deepEqual( siteViews( layout, 'right' ), [ 'explorer' ] );
} );

test( 'outside a project the explorer is in no site, its site takes no room, and the person\'s layout keeps its place', () =>
{
    const layout = defaultDockLayout();
    const shown = withoutView( layout, 'explorer' );

    assert.deepEqual( siteViews( shown, 'right' ), [], 'the right site is empty, so hidden' );
    assert.deepEqual( siteViews( shown, 'left' ), [ 'sidebar' ] );
    assert.equal( layout.views.explorer, 'right', 'where the person put it is unchanged' );

    const stacked = withoutView( moveView( layout, 'explorer', 'left' ), 'explorer' );

    assert.deepEqual( siteViews( stacked, 'left' ), [ 'sidebar' ], 'stacked with the sidebar, the sidebar has the site alone' );
} );

test( 'a site is as wide as its widest view allows: 400 for the sidebar, 600 with the explorer', () =>
{
    const layout = defaultDockLayout();

    assert.equal( clampSiteWidth( layout, 'left', 120 ), 200 );
    assert.equal( clampSiteWidth( layout, 'left', 900 ), 400 );
    assert.equal( clampSiteWidth( layout, 'right', 900 ), 600 );
    assert.equal( clampSiteWidth( layout, 'right', 312.6 ), 313 );
    assert.equal( clampSiteWidth( layout, 'left', Number.NaN ), 256 );
} );

test( 'a view moved stacks with the other, the site it left is empty, and widths stay in bounds', () =>
{
    let layout = defaultDockLayout();
    layout.sites.right.width = 560;

    layout = moveView( layout, 'explorer', 'left' );

    assert.deepEqual( siteViews( layout, 'left' ), [ 'sidebar', 'explorer' ] );
    assert.deepEqual( siteViews( layout, 'right' ), [] );
    assert.equal( siteWidest( layout, 'left' ), 600 );

    // The sidebar alone in the right site may be no wider than the sidebar.
    layout = moveView( layout, 'sidebar', 'right' );

    assert.deepEqual( siteViews( layout, 'right' ), [ 'sidebar' ] );
    assert.equal( layout.sites.right.width, 256, 'a view moved into an empty site starts at its usual width' );
    assert.equal( layout.sites.right.folded, false );
    assert.equal( moveView( layout, 'sidebar', 'right' ), layout, 'a view already there is not moved' );
    assert.equal( moveView( layout, 'nothing', 'left' ), layout );
} );

test( 'the boundary between two stacked views keeps each at least a fifth', () =>
{
    assert.equal( clampSplit( 0.05 ), 0.2 );
    assert.equal( clampSplit( 0.95 ), 0.8 );
    assert.equal( clampSplit( 0.4 ), 0.4 );
    assert.equal( clampSplit( Number.NaN ), 0.5 );
} );

test( 'the layout comes back as it was kept', () =>
{
    const storage = memoryStorage();
    let layout = moveView( defaultDockLayout(), 'explorer', 'left' );

    layout.sites.left = { width: 420, folded: true };
    layout.split.left = 0.3;
    keepDockLayout( storage, layout );

    assert.deepEqual( readDockLayout( storage ), layout );
} );

test( 'the sidebar width and fold kept before the sites are the left site\'s', () =>
{
    const storage = memoryStorage();
    storage.setItem( 'mila.sidebar.width', '9000' );
    storage.setItem( 'mila.sidebar.folded', 'true' );

    const layout = readDockLayout( storage );

    assert.equal( layout.sites.left.width, 400 );
    assert.equal( layout.sites.left.folded, true );
    assert.deepEqual( siteViews( layout, 'right' ), [ 'explorer' ] );
} );

test( 'a layout that cannot be read is the default, and keeping throws nothing', () =>
{
    const storage = memoryStorage();
    storage.setItem( 'mila.dock', '{ not json' );

    assert.deepEqual( readDockLayout( storage ), defaultDockLayout() );
    assert.deepEqual( readDockLayout( refusing ), defaultDockLayout() );
    assert.deepEqual( readDockLayout( null ), defaultDockLayout() );

    storage.setItem( 'mila.dock', JSON.stringify( { views: { sidebar: 'middle' }, sites: { right: { width: 'wide' } } } ) );

    assert.deepEqual( readDockLayout( storage ), defaultDockLayout() );
    assert.doesNotThrow( () => keepDockLayout( refusing, defaultDockLayout() ) );
} );
