// The window's dock sites (AssistantProjects.md 5): one left and one right of the pane, each holding the views placed in
// it, stacked with a boundary between two. A site is sized from its inner edge, as the sidebar was (200 px to its
// views' widest, the usual width at a double click), folds to a rail of its views' icons, and takes no room when empty.
// A narrow window's sites leave it, and slide over the pane from the bar's buttons.

import { element } from '../dom.js';
import { siteViews, clampSiteWidth, clampSplit, siteUsual, siteWidest } from './dock-layout.js';

const labels = { left: 'Left side width', right: 'Right side width' };

export function createSitesView( sites, views, actions )
{
    const handles = {};
    const splits = {};
    let dragging = null;

    for ( const site of [ 'left', 'right' ] )
    {
        const handle = element( 'div', 'site-handle' );

        handle.tabIndex = 0;
        handle.setAttribute( 'role', 'separator' );
        handle.setAttribute( 'aria-orientation', 'vertical' );
        handle.setAttribute( 'aria-label', labels[ site ] );
        handle.setAttribute( 'aria-valuemin', '200' );
        handle.title = 'Drag to resize; double-click for the usual width';
        handle.addEventListener( 'pointerdown', ( event ) => onEdgeDown( event, site ) );
        handle.addEventListener( 'pointermove', onMove );
        handle.addEventListener( 'pointerup', onUp );
        handle.addEventListener( 'pointercancel', onUp );
        handle.addEventListener( 'keydown', ( event ) => onEdgeKey( event, site ) );
        handle.addEventListener( 'dblclick', () => actions.resizeSite( site, siteUsual( actions.dockLayout(), site ), true ) );
        handles[ site ] = handle;

        const split = element( 'div', 'site-split' );

        split.tabIndex = 0;
        split.setAttribute( 'role', 'separator' );
        split.setAttribute( 'aria-orientation', 'horizontal' );
        split.setAttribute( 'aria-label', 'Boundary between the two views' );
        split.title = 'Drag to share the height; double-click for half each';
        split.addEventListener( 'pointerdown', ( event ) => onSplitDown( event, site ) );
        split.addEventListener( 'pointermove', onMove );
        split.addEventListener( 'pointerup', onUp );
        split.addEventListener( 'pointercancel', onUp );
        split.addEventListener( 'keydown', ( event ) => onSplitKey( event, site ) );
        split.addEventListener( 'dblclick', () => actions.splitSite( site, 0.5, true ) );
        splits[ site ] = split;
    }

    function begin( event, target, drag )
    {
        if ( event.button !== 0 )
            return;

        event.preventDefault();
        target.setPointerCapture( event.pointerId );
        dragging = drag;
        sites[ drag.site ].classList.add( 'resizing' );
        document.body.classList.add( drag.kind === 'edge' ? 'resizing-site' : 'resizing-split' );
    }

    function onEdgeDown( event, site )
    {
        const box = sites[ site ].getBoundingClientRect();

        begin( event, handles[ site ], { kind: 'edge', site, left: box.left, right: box.right } );
    }

    function onSplitDown( event, site )
    {
        const box = sites[ site ].getBoundingClientRect();

        begin( event, splits[ site ], { kind: 'split', site, top: box.top, height: box.height } );
    }

    // The left site's inner edge is its right one, and the right site's its left.
    function onMove( event )
    {
        if ( dragging === null )
            return;

        const layout = actions.dockLayout();

        if ( dragging.kind === 'edge' )
        {
            const width = dragging.site === 'left' ? event.clientX - dragging.left : dragging.right - event.clientX;

            actions.resizeSite( dragging.site, clampSiteWidth( layout, dragging.site, width ), false );

            return;
        }

        actions.splitSite( dragging.site, clampSplit( ( event.clientY - dragging.top ) / dragging.height ), false );
    }

    function onUp( event )
    {
        if ( dragging === null )
            return;

        const { site, kind } = dragging;
        const target = kind === 'edge' ? handles[ site ] : splits[ site ];
        const layout = actions.dockLayout();

        dragging = null;
        sites[ site ].classList.remove( 'resizing' );
        document.body.classList.remove( 'resizing-site', 'resizing-split' );

        if ( target.hasPointerCapture( event.pointerId ) )
            target.releasePointerCapture( event.pointerId );

        if ( kind === 'edge' )
            actions.resizeSite( site, layout.sites[ site ].width, true );
        else
            actions.splitSite( site, layout.split[ site ], true );
    }

    function onEdgeKey( event, site )
    {
        const outward = site === 'left' ? 'ArrowRight' : 'ArrowLeft';
        const inward = site === 'left' ? 'ArrowLeft' : 'ArrowRight';
        const step = event.key === outward ? 16 : event.key === inward ? -16 : 0;

        if ( step === 0 )
            return;

        const layout = actions.dockLayout();

        event.preventDefault();
        actions.resizeSite( site, clampSiteWidth( layout, site, layout.sites[ site ].width + step ), true );
    }

    function onSplitKey( event, site )
    {
        const step = event.key === 'ArrowDown' ? 0.05 : event.key === 'ArrowUp' ? -0.05 : 0;

        if ( step === 0 )
            return;

        event.preventDefault();
        actions.splitSite( site, clampSplit( actions.dockLayout().split[ site ] + step ), true );
    }

    /**
     * Each view in its site, in stacking order, with the boundary between two; the views move as the layout says. The
     * explorer's place holds the Workspace Explorer while the person is in no project (AssistantWorkspaceNodes.md 5.1).
     */
    function render( surface )
    {
        const layout = surface.layout;
        const viewOf = ( view ) => ( view === 'explorer' && surface.workspace === true ? views.workspace : views[ view ] );

        for ( const site of [ 'left', 'right' ] )
        {
            const holder = sites[ site ];
            const placed = siteViews( layout, site );
            const folded = layout.sites[ site ].folded && !surface.narrow;
            const wanted = [];

            placed.forEach( ( view, index ) =>
            {
                if ( index > 0 )
                    wanted.push( splits[ site ] );

                wanted.push( viewOf( view ) );
            } );

            wanted.push( handles[ site ] );

            // Moved only when the order differs, so a view keeps its scroll and focus while nothing changes.
            const current = Array.from( holder.children );

            if ( current.length !== wanted.length || current.some( ( child, index ) => child !== wanted[ index ] ) )
                holder.replaceChildren( ...wanted );

            // Folded, a site goes: the Navigator beside it is the rail that opens it again.
            holder.hidden = placed.length === 0 || folded;
            holder.classList.toggle( 'folded', folded );
            holder.classList.toggle( 'stacked', placed.length > 1 );
            holder.style.setProperty( '--site-width', layout.sites[ site ].width + 'px' );
            holder.dataset.views = placed.join( ' ' );

            for ( const view of placed )
                viewOf( view ).style.flex = '';

            if ( placed.length > 1 && !folded )
            {
                viewOf( placed[ 0 ] ).style.flex = layout.split[ site ] + ' 1 0';
                viewOf( placed[ 1 ] ).style.flex = ( 1 - layout.split[ site ] ) + ' 1 0';
            }

            handles[ site ].setAttribute( 'aria-valuemax', String( siteWidest( layout, site ) ) );
            handles[ site ].setAttribute( 'aria-valuenow', String( layout.sites[ site ].width ) );
            splits[ site ].setAttribute( 'aria-valuenow', String( Math.round( layout.split[ site ] * 100 ) ) );
        }
    }

    return { render };
}
