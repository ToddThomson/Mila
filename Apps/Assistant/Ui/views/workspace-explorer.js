// The Workspace Explorer (AssistantWorkspaceNodes.md 5.1): the Navigator's panel for the Workspace, a project
// finder and selector over the workspace's nodes. A tree whose levels open and close: the Workspace, its Projects held
// within one another, and its Chats as one row. A click selects and the pane shows what is selected -- a project's
// preview, or the selector of projects or chats with its search and filters; a double click or Enter opens a project,
// whose Project Explorer then takes the panel.

import { element, iconButton, setIcon, clear } from '../dom.js';
import { projectsWithin, projectState, activeChatId, projectHere, isWelcoming } from '../state.js';
import { stateDot, stateWords } from './place-parts.js';
import { chatHere } from './navigator.js';

const openKey = 'mila.workspace.open';

/**
 * The panel is the one of what the Navigator marks: the Workspace Explorer while the Workspace is marked -- its places
 * and a project previewed -- never in a project, nor while a chat in no project is marked (Todd's review, 2026-12-10: a
 * chat opened from the Chats selector was marked on the strip with the Workspace Explorer still shown).
 */
export function workspaceExplorerShown( state )
{
    return !isWelcoming( state ) && projectHere( state ) === null && chatHere( state ) === null;
}

/** The levels open when nothing was kept: the Workspace and its Projects, each project closed. */
export function defaultOpen()
{
    return new Set( [ 'workspace', 'projects' ] );
}

export function readOpen( storage )
{
    try
    {
        const kept = JSON.parse( storage?.getItem( openKey ) ?? 'null' );

        return Array.isArray( kept ) ? new Set( kept.filter( ( key ) => typeof key === 'string' ) ) : defaultOpen();
    } catch {
        return defaultOpen();
    }
}

function keepOpen( storage, open )
{
    try
    {
        storage?.setItem( openKey, JSON.stringify( Array.from( open ) ) );
    } catch {
        // Not kept: the tree opens on its defaults next time.
    }
}

/** Projects held directly by @p id (null for the Workspace), by name, so a node keeps its place in the tree. */
function byName( state, id )
{
    return projectsWithin( state, id ).slice().sort( ( left, right ) => left.name.localeCompare( right.name, undefined, { sensitivity: 'base' } ) );
}

/** The projects that hold @p id, nearest first. */
export function holdersOf( state, id )
{
    const holders = [];
    const seen = new Set( [ id ] );
    let current = state.projects.find( ( project ) => project.id === id );

    while ( current !== undefined && typeof current.within === 'string' && !seen.has( current.within ) )
    {
        seen.add( current.within );
        current = state.projects.find( ( project ) => project.id === current.within );

        if ( current !== undefined )
            holders.push( current );
    }

    return holders;
}

/**
 * The tree's rows in order, each `{key, kind, id, label, depth, count, expandable, expanded, current, state, active}`:
 * the Workspace, *Projects* and the projects within one another under it while each level is in @p open, then
 * *Chats*, the chats in no project, as one row.
 */
export function workspaceTreeRows( state, open )
{
    const rows = [];
    const active = activeChatId( state );
    const activeProject = active === null ? null : state.conversations.find( ( item ) => item.id === active )?.project ?? null;
    const workspaceOpen = open.has( 'workspace' );

    rows.push( { key: 'workspace', kind: 'workspace', id: null, label: 'Workspace', depth: 0, count: null, expandable: true,
        expanded: workspaceOpen, current: state.place === 'workspace', state: null, active: false } );

    if ( !workspaceOpen )
        return rows;

    const projectsOpen = open.has( 'projects' );

    // No counts on Projects or Chats (Todd's review, 2026-12-10: "The numbers for projects and chats in the Workspace
    // Explorer need to go").
    rows.push( { key: 'projects', kind: 'projects', id: null, label: 'Projects', depth: 1, count: null,
        expandable: state.projects.length > 0, expanded: projectsOpen, current: state.place === 'projects', state: null, active: false } );

    // Each project is drawn once, whatever its record says.
    const placed = new Set();

    function addProjects( holder, depth )
    {
        for ( const project of byName( state, holder ) )
        {
            if ( placed.has( project.id ) )
                continue;

            placed.add( project.id );

            const key = 'project:' + project.id;
            const held = projectsWithin( state, project.id ).length > 0;
            const expanded = held && open.has( key );

            rows.push( { key, kind: 'project', id: project.id, label: project.name, depth, count: null, expandable: held, expanded,
                current: state.place === 'preview' && state.previewId === project.id, state: projectState( state, project.id ),
                active: project.id === activeProject } );

            if ( expanded )
                addProjects( project.id, depth + 1 );
        }
    }

    if ( projectsOpen )
        addProjects( null, 2 );

    rows.push( { key: 'chats', kind: 'chats', id: null, label: 'Chats', depth: 1, count: null,
        expandable: false, expanded: false, current: state.place === 'chats', state: null, active: false } );

    return rows;
}

const kindIcons = { workspace: 'workspace', projects: 'projects', project: 'projects', chats: 'chats' };

export function createWorkspaceExplorerView( root, storage, actions )
{
    const head = element( 'div', 'explorer-head' );
    const icon = element( 'span', 'explorer-icon' );
    const title = element( 'div', 'explorer-title', 'Workspace Explorer' );
    const rail = iconButton( 'quiet-icon explorer-rail', 'workspace', 'Workspace Explorer', 'workspace-fold' );
    const tree = element( 'div', 'explorer-tree' );
    const open = readOpen( storage );
    let lastKey = '';
    let lastPreview = null;

    setIcon( icon, 'workspace' );
    tree.setAttribute( 'role', 'tree' );
    tree.setAttribute( 'aria-label', 'Workspace Explorer' );
    head.append( icon, title );
    root.append( rail, head, tree );

    function toggle( key )
    {
        if ( open.has( key ) )
            open.delete( key );
        else
            open.add( key );

        keepOpen( storage, open );
        lastKey = '';
        actions.rerender();
    }

    /** A click selects: the pane shows the place or the project's preview. */
    function select( row )
    {
        const kind = row.dataset.kind;

        if ( kind === 'project' )
            actions.previewProject( row.dataset.identifier );
        else if ( kind === 'workspace' || kind === 'projects' || kind === 'chats' )
            actions.openPlace( kind );
    }

    root.addEventListener( 'click', ( event ) =>
    {
        const target = event.target.closest( '[data-action]' );

        if ( target === null || !root.contains( target ) )
            return;

        if ( target.dataset.action === 'workspace-fold' )
        {
            actions.foldView( 'explorer' );

            return;
        }

        const row = target.closest( '.explorer-row' );

        if ( row === null )
            return;

        if ( target.dataset.action === 'workspace-toggle' )
        {
            event.stopPropagation();
            toggle( row.dataset.key );

            return;
        }

        select( row );
    } );

    root.addEventListener( 'dblclick', ( event ) =>
    {
        const row = event.target.closest( '.explorer-row[data-kind="project"]' );

        if ( row === null || event.target.closest( '[data-action="workspace-toggle"]' ) !== null )
            return;

        event.preventDefault();
        actions.openProjectPanel( row.dataset.identifier );
    } );

    tree.addEventListener( 'keydown', ( event ) =>
    {
        const row = event.target.closest( '.explorer-row' );

        if ( row === null )
            return;

        const expandable = row.dataset.expandable === 'true';
        const expanded = row.getAttribute( 'aria-expanded' ) === 'true';

        if ( event.key === 'Enter' && row.dataset.kind === 'project' )
        {
            event.preventDefault();
            actions.openProjectPanel( row.dataset.identifier );
        }
        else if ( event.key === 'Enter' || event.key === ' ' )
        {
            event.preventDefault();
            select( row );
        }
        else if ( ( event.key === 'ArrowRight' && expandable && !expanded ) || ( event.key === 'ArrowLeft' && expanded ) )
        {
            event.preventDefault();
            toggle( row.dataset.key );
        }
        else if ( event.key === 'ArrowDown' || event.key === 'ArrowUp' )
        {
            const rows = Array.from( tree.querySelectorAll( '.explorer-row' ) );
            const next = rows[ rows.indexOf( row ) + ( event.key === 'ArrowDown' ? 1 : -1 ) ];

            if ( next !== undefined )
            {
                event.preventDefault();
                next.focus();
            }
        }
    } );

    function rowOf( entry )
    {
        const line = element( 'div', 'explorer-row workspace-' + entry.kind );
        const arrow = element( 'span', 'explorer-arrow' );
        const status = element( 'span', 'explorer-status' );
        const kind = element( 'span', 'explorer-kind' );

        line.dataset.action = 'workspace-row';
        line.dataset.kind = entry.kind;
        line.dataset.key = entry.key;
        line.dataset.expandable = entry.expandable ? 'true' : 'false';
        line.style.setProperty( '--depth', String( entry.depth ) );
        line.tabIndex = 0;
        line.title = entry.label;
        line.setAttribute( 'role', 'treeitem' );
        line.setAttribute( 'aria-level', String( entry.depth + 1 ) );

        if ( entry.id !== null )
            line.dataset.identifier = entry.id;

        if ( entry.expandable )
        {
            line.setAttribute( 'aria-expanded', entry.expanded ? 'true' : 'false' );
            arrow.dataset.action = 'workspace-toggle';
            setIcon( arrow, entry.expanded ? 'chevronDown' : 'chevronRight' );
        }

        // A project's state, waiting on the person or under way, is its dot; a quiet one has none.
        if ( entry.state === 'waiting' || entry.state === 'active' )
        {
            status.append( stateDot( entry.state ) );
            line.title = entry.label + ' · ' + stateWords[ entry.state ];
        }

        setIcon( kind, kindIcons[ entry.kind ] );
        line.append( arrow, status, kind, element( 'span', 'explorer-name', entry.label ) );

        if ( entry.count !== null )
            line.append( element( 'span', 'explorer-count', String( entry.count ) ) );

        if ( entry.current )
            line.setAttribute( 'aria-current', 'page' );

        // The project Mila's active chat is in (AssistantInterface.md 4.7).
        if ( entry.active )
        {
            line.classList.add( 'active-chat' );
            line.title += ' · Active';
        }

        return line;
    }

    function render( state, surface )
    {
        const layout = surface.layout;
        const site = layout.views.explorer;
        const folded = site !== null && layout.sites[ site ].folded && !surface.narrow;

        // A project previewed from elsewhere -- the selector, Search, Mila -- is shown in the tree, its holders opened.
        const preview = state.place === 'preview' ? state.previewId : null;

        if ( preview !== null && preview !== lastPreview )
        {
            open.add( 'workspace' );
            open.add( 'projects' );

            for ( const holder of holdersOf( state, preview ) )
                open.add( 'project:' + holder.id );
        }

        lastPreview = preview;

        const rows = workspaceTreeRows( state, open );
        const key = JSON.stringify( [ rows, folded ] );

        if ( key === lastKey )
            return;

        lastKey = key;
        root.classList.toggle( 'folded', folded );
        rail.title = 'Workspace Explorer';

        const focused = tree.contains( document.activeElement ) ? document.activeElement.closest( '.explorer-row' )?.dataset.key ?? null : null;

        clear( tree );
        tree.append( ...rows.map( rowOf ) );

        if ( focused !== null )
            tree.querySelector( '.explorer-row[data-key="' + CSS.escape( focused ) + '"]' )?.focus();

        tree.querySelector( '.explorer-row[aria-current="page"]' )?.scrollIntoView( { block: 'nearest' } );
    }

    return { render };
}
