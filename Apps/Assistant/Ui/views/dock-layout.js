// The window's two dock sites (AssistantProjects.md 5): which view sits in which site, each site's width and fold, and
// the boundary between two views stacked in one. The person's, kept in the window's own storage, which may refuse or be
// empty, so every read falls back to the defaults; a layout that cannot be read is the default.

export const siteNarrowest = 200;
export const siteFoldedWidth = 56;

/**
 * The views a site can hold, in the order they stack. The sidebar became the Navigator, a strip outside the sites. The
 * conversation with Mila is one, beside the place rather than over it (Todd's review, 2026-12-10: the conversation risen
 * over a project's page covered it, and lowered it was nowhere to be seen).
 */
export const viewNames = [ 'conversation', 'explorer', 'properties' ];

/** How wide a site may be dragged, by the widest of the views in it. */
const viewWidest = { conversation: 760, explorer: 600, properties: 520 };

/** A site's width at a double click on its edge, and when it is first shown, by the first view in it. */
const viewUsual = { conversation: 420, explorer: 280, properties: 300 };

// Kept under a new name with the Navigator, whose explorer starts beside it on the left.
const layoutKey = 'mila.navigator.dock';

// The layout's version: at 2 the Properties' site starts folded (Todd's walk, 2026-12-07: "The Properties view should be
// collapsible ( the defaulted state ) for the file viewer"), so a layout kept before it is read with that site folded.
const layoutVersion = 2;

export function defaultDockLayout()
{
    return {
        views: { conversation: 'right', explorer: 'left', properties: 'right' },
        sites: { left: { width: viewUsual.explorer, folded: false }, right: { width: viewUsual.conversation, folded: true } },
        split: { left: 0.5, right: 0.5 }
    };
}

function isSite( site )
{
    return site === 'left' || site === 'right';
}

/** The views in a site, in stacking order; an empty site takes no room. */
export function siteViews( layout, site )
{
    return viewNames.filter( ( view ) => layout.views[ view ] === site );
}

/** The other site. */
export function otherSite( site )
{
    return site === 'left' ? 'right' : 'left';
}

/** The widest a site may be, from the views in it. */
export function siteWidest( layout, site )
{
    const views = siteViews( layout, site );

    return views.length === 0 ? viewWidest.explorer : Math.max( ...views.map( ( view ) => viewWidest[ view ] ) );
}

/** A site's usual width, from the first view in it. */
export function siteUsual( layout, site )
{
    const views = siteViews( layout, site );

    return views.length === 0 ? viewUsual.explorer : viewUsual[ views[ 0 ] ];
}

/** A dragged or stored width, whole pixels within the site's bounds. */
export function clampSiteWidth( layout, site, width )
{
    if ( !Number.isFinite( width ) )
        return siteUsual( layout, site );

    return Math.round( Math.min( siteWidest( layout, site ), Math.max( siteNarrowest, width ) ) );
}

/** The share of a site's height the first of two stacked views takes, neither smaller than a fifth. */
export function clampSplit( share )
{
    if ( !Number.isFinite( share ) )
        return 0.5;

    return Math.min( 0.8, Math.max( 0.2, share ) );
}

/** The layout with @p view moved to @p site, each site's width held within its new bounds. */
export function moveView( layout, view, site )
{
    if ( !viewNames.includes( view ) || !isSite( site ) || layout.views[ view ] === site )
        return layout;

    const moved = { ...layout, views: { ...layout.views, [ view ]: site }, sites: { ...layout.sites } };
    const from = layout.views[ view ];

    // A view moved into an empty site starts it at that view's usual width, and unfolded, so it is seen to arrive.
    if ( siteViews( layout, site ).length === 0 )
        moved.sites[ site ] = { width: viewUsual[ view ], folded: false };

    for ( const each of [ site, from ] )
        moved.sites[ each ] = { ...moved.sites[ each ], width: clampSiteWidth( moved, each, moved.sites[ each ].width ) };

    return moved;
}

/**
 * The layout as the window shows it while @p view has nothing to show: in no site, so it takes no room and an emptied
 * site none either. The person's layout is unchanged, so the view returns where they put it.
 */
export function withoutView( layout, view )
{
    return { ...layout, views: { ...layout.views, [ view ]: null } };
}

/** Whatever was stored, as a layout: each view in a site, each site's width within its bounds. */
function checked( stored )
{
    const layout = defaultDockLayout();

    if ( stored === null || typeof stored !== 'object' )
        return layout;

    for ( const view of viewNames )
    {
        if ( isSite( stored.views?.[ view ] ) )
            layout.views[ view ] = stored.views[ view ];
    }

    for ( const site of [ 'left', 'right' ] )
    {
        const kept = stored.sites?.[ site ];
        const folded = stored.v === layoutVersion ? kept?.folded === true : kept?.folded === true || layout.views.properties === site;

        layout.sites[ site ] = {
            width: clampSiteWidth( layout, site, Number( kept?.width ) ),
            folded
        };
        layout.split[ site ] = clampSplit( Number( stored.split?.[ site ] ) );
    }

    return layout;
}

export function readDockLayout( storage )
{
    try
    {
        const stored = storage.getItem( layoutKey );

        return stored === null ? defaultDockLayout() : checked( JSON.parse( stored ) );
    } catch {
        return defaultDockLayout();
    }
}

export function keepDockLayout( storage, layout )
{
    try
    {
        storage.setItem( layoutKey, JSON.stringify( { v: layoutVersion, views: layout.views, sites: layout.sites, split: layout.split } ) );
    } catch {
        // Not kept: the window opens on the defaults next time.
    }
}
