// The window's two dock sites (AssistantProjects.md 5): which view sits in which site, each site's width and fold, and
// the boundary between two views stacked in one. The person's, kept in the window's own storage, which may refuse or be
// empty, so every read falls back to the defaults; a layout that cannot be read is the default.

export const siteNarrowest = 200;
export const siteFoldedWidth = 56;

/** The views a site can hold, in the order they stack. */
export const viewNames = [ 'sidebar', 'explorer' ];

/** How wide a site may be dragged, by the widest of the views in it. */
const viewWidest = { sidebar: 400, explorer: 600 };

/** A site's width at a double click on its edge, and when it is first shown, by the first view in it. */
const viewUsual = { sidebar: 256, explorer: 280 };

const layoutKey = 'mila.dock';

// The sidebar's width and fold before it had a site, read once for the site that holds it.
const sidebarWidthKey = 'mila.sidebar.width';
const sidebarFoldedKey = 'mila.sidebar.folded';

export function defaultDockLayout()
{
    return {
        views: { sidebar: 'left', explorer: 'right' },
        sites: { left: { width: viewUsual.sidebar, folded: false }, right: { width: viewUsual.explorer, folded: false } },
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

    return views.length === 0 ? viewWidest.sidebar : Math.max( ...views.map( ( view ) => viewWidest[ view ] ) );
}

/** A site's usual width, from the first view in it. */
export function siteUsual( layout, site )
{
    const views = siteViews( layout, site );

    return views.length === 0 ? viewUsual.sidebar : viewUsual[ views[ 0 ] ];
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

        layout.sites[ site ] = {
            width: clampSiteWidth( layout, site, Number( kept?.width ) ),
            folded: kept?.folded === true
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

        if ( stored !== null )
            return checked( JSON.parse( stored ) );

        // Before the sites, the sidebar's width and fold were kept on their own; they are the left site's.
        const layout = defaultDockLayout();
        const width = storage.getItem( sidebarWidthKey );

        if ( width !== null )
            layout.sites.left.width = clampSiteWidth( layout, 'left', Number( width ) );

        layout.sites.left.folded = storage.getItem( sidebarFoldedKey ) === 'true';

        return layout;
    } catch {
        return defaultDockLayout();
    }
}

export function keepDockLayout( storage, layout )
{
    try
    {
        storage.setItem( layoutKey, JSON.stringify( { views: layout.views, sites: layout.sites, split: layout.split } ) );
    } catch {
        // Not kept: the window opens on the defaults next time.
    }
}
