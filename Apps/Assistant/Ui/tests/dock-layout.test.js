// The window's dock sites (AssistantProjects.md 5), since the Navigator (Todd's walk 22, 2026-11-30): the explorer is
// the one view, starting on the left beside the strip; a site's width stays within its bounds, and the layout is kept in
// the window's own storage, the defaults when it cannot be read.

import { test } from 'node:test';
import assert from 'node:assert/strict';
import { defaultDockLayout, readDockLayout, keepDockLayout, moveView, siteViews, clampSiteWidth, clampSplit, withoutView }
    from '../views/dock-layout.js';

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

// The conversation is never in a side panel (Todd, 2026-12-12: "No side panels except for properties, etc. Not the chat").
test( 'the explorer starts on the left, beside the Navigator, Properties on the right, and the conversation in neither', () =>
{
    const layout = defaultDockLayout();

    assert.deepEqual( siteViews( layout, 'left' ), [ 'explorer' ] );
    assert.deepEqual( siteViews( layout, 'right' ), [ 'properties' ] );
    assert.equal( layout.sites.right.width, 300, 'Properties\' usual width' );
    assert.equal( moveView( layout, 'conversation', 'left' ), layout, 'the conversation is no view a site holds' );
} );

test( 'a layout kept while the conversation was a side view is read without it', () =>
{
    const storage = memoryStorage();

    storage.setItem( 'mila.navigator.dock', JSON.stringify( { v: 2, views: { conversation: 'right', explorer: 'left', properties: 'right' },
        sites: { left: { width: 280, folded: false }, right: { width: 420, folded: false } } } ) );

    const read = readDockLayout( storage );

    assert.deepEqual( siteViews( read, 'right' ), [ 'properties' ] );
    assert.equal( read.views.conversation, undefined );
    assert.equal( read.sites.right.width, 420, 'within Properties\' bounds, so kept' );
} );

// Todd's walk, 2026-12-07: "The Properties view should be collapsible ( the defaulted state ) for the file viewer".
test( 'Properties starts folded, in a layout kept before that too, and the person\'s choice is kept after', () =>
{
    assert.equal( defaultDockLayout().sites.right.folded, true );
    assert.equal( defaultDockLayout().sites.left.folded, false );

    const before = memoryStorage();
    before.setItem( 'mila.navigator.dock', JSON.stringify( { views: { explorer: 'left', properties: 'right' },
        sites: { left: { width: 300, folded: false }, right: { width: 320, folded: false } } } ) );

    const read = readDockLayout( before );

    assert.equal( read.sites.right.folded, true );
    assert.equal( read.sites.right.width, 320 );
    assert.equal( read.sites.left.folded, false );

    const opened = { ...read, sites: { ...read.sites, right: { ...read.sites.right, folded: false } } };
    const storage = memoryStorage();

    keepDockLayout( storage, opened );
    assert.equal( readDockLayout( storage ).sites.right.folded, false, 'opened by the person, it stays open' );
} );

test( 'outside a project the explorer is in no site, its site takes no room, and the person\'s layout keeps its place', () =>
{
    const layout = defaultDockLayout();
    const shown = withoutView( layout, 'explorer' );

    assert.deepEqual( siteViews( shown, 'left' ), [], 'the left site is empty, so hidden' );
    assert.equal( layout.views.explorer, 'left', 'where it was is unchanged' );
} );

test( 'a site is as wide as the explorer allows', () =>
{
    const layout = defaultDockLayout();

    assert.equal( clampSiteWidth( layout, 'left', 120 ), 200 );
    assert.equal( clampSiteWidth( layout, 'left', 900 ), 600 );
    assert.equal( clampSiteWidth( layout, 'left', 312.6 ), 313 );
    assert.equal( clampSiteWidth( layout, 'left', Number.NaN ), 280 );
} );

test( 'a view moved into an empty site starts it at its usual width, unfolded, and stacks in a site that has one', () =>
{
    let layout = moveView( defaultDockLayout(), 'properties', 'left' );

    assert.deepEqual( siteViews( layout, 'left' ), [ 'explorer', 'properties' ] );
    assert.deepEqual( siteViews( layout, 'right' ), [] );

    layout = moveView( layout, 'explorer', 'right' );

    assert.deepEqual( siteViews( layout, 'right' ), [ 'explorer' ] );
    assert.equal( layout.sites.right.width, 280 );
    assert.equal( layout.sites.right.folded, false );
    assert.equal( moveView( layout, 'explorer', 'right' ), layout, 'a view already there is not moved' );
    assert.equal( moveView( layout, 'sidebar', 'left' ), layout, 'the sidebar is no longer a view' );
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
    const layout = defaultDockLayout();

    layout.sites.left = { width: 420, folded: true };
    keepDockLayout( storage, layout );

    assert.deepEqual( readDockLayout( storage ), layout );
} );

test( 'a layout kept before the Navigator is not read, so the explorer starts beside it', () =>
{
    const storage = memoryStorage();
    storage.setItem( 'mila.dock', JSON.stringify( { views: { sidebar: 'left', explorer: 'right' } } ) );
    storage.setItem( 'mila.sidebar.width', '9000' );

    assert.deepEqual( readDockLayout( storage ), defaultDockLayout() );
} );

test( 'a layout that cannot be read is the default, and keeping throws nothing', () =>
{
    const storage = memoryStorage();
    storage.setItem( 'mila.navigator.dock', '{ not json' );

    assert.deepEqual( readDockLayout( storage ), defaultDockLayout() );
    assert.deepEqual( readDockLayout( refusing ), defaultDockLayout() );
    assert.deepEqual( readDockLayout( null ), defaultDockLayout() );

    storage.setItem( 'mila.navigator.dock', JSON.stringify( { views: { explorer: 'middle' }, sites: { left: { width: 'wide' } } } ) );

    assert.deepEqual( readDockLayout( storage ), defaultDockLayout() );
    assert.doesNotThrow( () => keepDockLayout( refusing, defaultDockLayout() ) );
} );
