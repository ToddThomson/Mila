// The sidebar (AssistantInterface.md 4.1): always the same places, with where the person is marked among them; the
// recent chats; and Settings at its foot. The model is the bar's (4.2). It is a view in a dock site, which sizes it
// and folds it to a rail of icons, and it moves to the other site from its head's menu (AssistantProjects.md 5).

import { element, button, iconButton, setIcon, clear } from '../dom.js';
import { recentChats, moreRecentChats, sidebarTree, projectHere } from '../state.js';
import { stateDot, stateWords } from './place-parts.js';
import { openViewMenu } from './view-menu.js';

export function createSidebarView( root, actions )
{
    const head = element( 'div', 'sidebar-head' );
    const more = iconButton( 'quiet-icon view-more', 'more', 'More for the sidebar', 'sidebar-menu' );
    const fold = iconButton( 'quiet-icon sidebar-fold', 'sidebar', 'Fold the sidebar', 'fold-sidebar' );
    const top = element( 'div', 'sidebar-top' );
    const foot = element( 'div', 'sidebar-foot' );
    const development = element( 'div', 'development' );
    let lastKey = '';
    let lastFolded = null;
    let site = 'left';

    // The projects the person opened and closed in the tree; the open chat's project opens unless closed (4.1).
    const opened = new Set();
    const closed = new Set();
    let lastChat = null;

    // A project's groups the person opened and closed, as `<project>:chats`.
    const groupsOpened = new Set();
    const groupsClosed = new Set();

    development.id = 'development';
    development.hidden = true;
    more.setAttribute( 'aria-haspopup', 'menu' );
    head.append( more, fold );
    root.append( head, top, foot );

    function onClick( event )
    {
        const target = event.target.closest( '[data-action]' );

        if ( target === null || !root.contains( target ) )
            return;

        const action = target.dataset.action;

        if ( action === 'fold-sidebar' )
            actions.foldView( 'sidebar' );

        if ( action === 'sidebar-menu' )
        {
            const other = site === 'left' ? 'right' : 'left';

            openViewMenu( root, more, [ { label: other === 'right' ? 'Move to the right' : 'Move to the left', choose: () => actions.moveView( 'sidebar', other ) } ] );
        }

        // The project's own folder in the Project Explorer, which follows the place shown (AssistantProjects.md 4.5).
        if ( action === 'show-files' )
            actions.showFiles( target.dataset.project );

        if ( action === 'toggle-section' )
            actions.toggleSidebarSection( target.dataset.section );

        // Opened or closed here only, so a project closed stays closed while its chat is open (4.1).
        if ( action === 'toggle-project' )
        {
            const id = target.dataset.project;
            const open = target.getAttribute( 'aria-expanded' ) === 'true';

            if ( open )
            {
                opened.delete( id );
                closed.add( id );
            }
            else
            {
                closed.delete( id );
                opened.add( id );
            }

            lastKey = '';
            actions.rerender();
        }

        if ( action === 'toggle-group' )
        {
            const key = target.dataset.project + ':' + target.dataset.group;
            const open = target.getAttribute( 'aria-expanded' ) === 'true';

            ( open ? groupsOpened : groupsClosed ).delete( key );
            ( open ? groupsClosed : groupsOpened ).add( key );
            lastKey = '';
            actions.rerender();
        }

        if ( action === 'open-place' )
            actions.openPlace( target.dataset.place );

        if ( action === 'open-conversation' )
            actions.openConversation( target.dataset.identifier );

        if ( action === 'open-project' )
            actions.openProject( target.dataset.project );

        // Mila is asked for a project here; the sheet that makes one without asking is on All projects (4.1).
        if ( action === 'new-project' )
            actions.askForProject();

        if ( action === 'open-search' )
            actions.openSearch();

        if ( action === 'open-settings' )
            actions.openSettings( null );
    }

    root.addEventListener( 'click', onClick );

    // Folded, an item is its icon alone, so its name is its tooltip and its accessible name.
    function named( item, label, folded )
    {
        if ( folded )
        {
            item.title = label;
            item.setAttribute( 'aria-label', label );
        }

        return item;
    }

    function placeItem( place, label, icon, current, count, folded )
    {
        const item = named( button( 'side-item', null, 'open-place' ), label, folded );
        const holder = element( 'span', 'side-icon' );
        const name = element( 'span', 'side-label', label );

        setIcon( holder, icon );
        item.dataset.place = place;
        item.append( holder, name );

        if ( count !== null )
            item.append( element( 'span', 'side-count', String( count ) ) );

        if ( current )
            item.setAttribute( 'aria-current', 'page' );

        return item;
    }

    function renderTop( state, surface, folded )
    {
        const search = named( button( 'side-item', null, 'open-search' ), 'Search (' + actions.shortcutLabel( 'K' ) + ')', folded );
        const searchIcon = element( 'span', 'side-icon' );
        const shortcut = element( 'kbd' );
        setIcon( searchIcon, 'search' );
        shortcut.dataset.shortcut = 'K';
        shortcut.textContent = actions.shortcutLabel( 'K' );
        search.append( searchIcon, element( 'span', 'side-label', 'Search' ), shortcut );

        // Open, a project or a chat is marked in its own list below; folded, those lists are gone, so its place is.
        const place = state.place;
        const inProjects = place === 'projects' || ( folded && place === 'project' );
        const inChats = place === 'chats' || ( folded && place === 'chat' );
        const places = [
            placeItem( 'workspace', 'Workspace', 'workspace', place === 'workspace', null, folded ),
            placeItem( 'projects', 'Projects', 'projects', inProjects, state.projects.length, folded ),
            placeItem( 'chats', 'Chats', 'chats', inChats, state.conversations.length, folded ),
            placeItem( 'activity', 'Activity', 'activity', place === 'activity', null, folded )
        ];

        clear( top );
        top.append( search, element( 'div', 'side-rule' ), ...places );

        // The projects as a tree, then New project; left out while there are none (4.1), when New project is under
        // Projects. Folded, New project stays and the lists go (4.10).
        const create = named( button( 'side-item side-new', null, 'new-project' ), 'New project', folded );
        const createIcon = element( 'span', 'side-icon' );

        setIcon( createIcon, 'plus' );
        create.append( createIcon, element( 'span', 'side-label', 'New project' ) );

        if ( folded )
        {
            top.append( create );

            return;
        }

        const tree = sidebarTree( state, opened, closed );

        if ( tree.projects.length > 0 )
        {
            top.append( heading( 'projects', 'Projects', state.projects.length, surface.sidebarHidden.projects ) );

            if ( !surface.sidebarHidden.projects )
            {
                for ( const branch of tree.projects )
                    top.append( ...projectBranch( state, branch ) );

                if ( tree.more > 0 )
                    top.append( showAll( 'projects', 'Show all projects' ) );

                top.append( create );
            }
        }
        else if ( place === 'projects' )
        {
            top.append( element( 'div', 'side-title', 'Projects' ), create );
        }

        const recent = recentChats( state );

        if ( recent.length === 0 )
            return;

        top.append( heading( 'chats', 'Recent chats', null, surface.sidebarHidden.chats ) );

        if ( surface.sidebarHidden.chats )
            return;

        for ( const item of recent )
            top.append( chatRow( state, item ) );

        if ( moreRecentChats( state ) > 0 )
            top.append( showAll( 'chats', 'Show all chats' ) );
    }

    /** A list's heading, which shows and hides the list: its arrow points up while the list shows (4.1). */
    function heading( section, label, count, hidden )
    {
        const made = button( 'side-title side-heading', null, 'toggle-section' );
        const arrow = element( 'span', 'side-heading-arrow' );

        setIcon( arrow, hidden ? 'chevronDown' : 'chevronUp' );
        made.dataset.section = section;
        made.setAttribute( 'aria-expanded', hidden ? 'false' : 'true' );
        made.title = ( hidden ? 'Show ' : 'Hide ' ) + label.toLowerCase();
        made.append( element( 'span', 'side-heading-label', label ) );

        if ( count !== null )
            made.append( element( 'span', 'side-count', String( count ) ) );

        made.append( arrow );

        return made;
    }

    function showAll( place, label )
    {
        const made = button( 'side-item side-more', null, 'open-place' );

        made.dataset.place = place;
        made.append( element( 'span', 'side-label', label ) );

        return made;
    }

    // Each kind its own icon (Todd's walk 12, 2026-11-28: "nothing to distinguish a "chat" and a "project" or a "file"").
    function kindIcon( icon )
    {
        const holder = element( 'span', 'side-icon' );
        setIcon( holder, icon );

        return holder;
    }

    function chatRow( state, item )
    {
        const row = button( 'side-item side-chat', null, 'open-conversation' );

        row.dataset.identifier = item.id;
        row.title = item.title;
        row.append( kindIcon( 'chats' ), element( 'span', 'side-label', item.title ) );

        if ( state.place === 'chat' && item.id === state.conversationId )
            row.setAttribute( 'aria-current', 'page' );

        return row;
    }

    /** A project's group of one kind, with its own arrow and count; open, its rows sit on a guide line (4.1). */
    function group( id, kind, label, rows, total, open )
    {
        const line = button( 'side-group', null, 'toggle-group' );
        const arrow = element( 'span', 'side-disclosure-arrow' );

        setIcon( arrow, open ? 'chevronDown' : 'chevronRight' );
        line.dataset.project = id;
        line.dataset.group = kind;
        line.setAttribute( 'aria-expanded', open ? 'true' : 'false' );
        line.append( arrow, element( 'span', 'side-label', label ), element( 'span', 'side-count', String( total ) ) );

        if ( !open )
            return [ line ];

        const children = element( 'div', 'side-children' );
        children.append( ...rows );

        return [ line, children ];
    }

    function moreRow( id, label )
    {
        const all = button( 'side-item side-more', null, 'open-project' );
        all.dataset.project = id;
        all.append( element( 'span', 'side-label', label ) );

        return all;
    }

    // A group is open as the person left it; untouched, Chats is open.
    function groupOpen( id, kind )
    {
        const key = id + ':' + kind;

        if ( groupsOpened.has( key ) )
            return true;

        return !groupsClosed.has( key );
    }

    /**
     * A project as a folder holding its chats, with *Show its files* for its folder in the Project Explorer; the project
     * the person is in is marked (4.1, AssistantProjects.md 4.5).
     */
    function projectBranch( state, branch )
    {
        const { summary, open, here } = branch;
        const id = summary.project.id;
        const line = element( 'div', 'side-branch' );
        const disclosure = button( 'side-disclosure', null, 'toggle-project' );
        const row = button( 'side-item side-project', null, 'open-project' );
        const icon = kindIcon( open ? 'folderOpen' : 'folder' );

        // The project's state is a badge on its folder, shown while it waits on the person or is under way; a quiet
        // project's folder is the folder alone.
        icon.classList.add( 'side-project-icon' );

        if ( summary.state !== 'quiet' )
            icon.append( stateDot( summary.state ) );
        setIcon( disclosure, open ? 'chevronDown' : 'chevronRight' );
        disclosure.dataset.project = id;
        disclosure.setAttribute( 'aria-expanded', open ? 'true' : 'false' );
        disclosure.setAttribute( 'aria-label', ( open ? 'Close ' : 'Open ' ) + summary.project.name );
        row.dataset.project = id;
        row.title = summary.project.name + ' · ' + stateWords[ summary.state ];
        row.append( icon, element( 'span', 'side-label', summary.project.name ) );

        if ( state.place === 'project' && here )
            row.setAttribute( 'aria-current', 'page' );
        else if ( here )
            row.classList.add( 'here' );

        line.append( disclosure, row );

        if ( summary.project.root )
        {
            const files = iconButton( 'quiet-icon side-show-files', 'tree', 'Show its files', 'show-files' );

            files.dataset.project = id;
            line.append( files );
        }

        if ( !open )
            return [ line ];

        const chatRows = branch.chats.map( ( item ) => chatRow( state, item ) );
        const chatTotal = branch.chats.length + branch.more;

        if ( branch.more > 0 )
            chatRows.push( moreRow( id, 'All ' + chatTotal + ' chats' ) );

        const children = element( 'div', 'side-children' );

        children.append( ...group( id, 'chats', 'Chats', chatRows, chatTotal, groupOpen( id, 'chats' ) ) );

        return [ line, children ];
    }

    // Settings and its shortcut; About Mila Assistant, the License and What Mila can reach are in Settings' About.
    function renderFoot( folded )
    {
        const settings = named( button( 'side-item', null, 'open-settings' ), 'Settings (' + actions.shortcutLabel( ',' ) + ')', folded );
        const settingsIcon = element( 'span', 'side-icon' );
        const shortcut = element( 'kbd' );

        setIcon( settingsIcon, 'settings' );
        shortcut.textContent = actions.shortcutLabel( ',' );
        settings.append( settingsIcon, element( 'span', 'side-label', 'Settings' ), shortcut );

        clear( foot );
        foot.append( settings, development );
    }

    function render( state, surface )
    {
        // A narrow window's sites slide over the pane, open, whatever the wide window's fold (4.10).
        site = surface.layout.views.sidebar;

        const folded = surface.layout.sites[ site ].folded && !surface.narrow;
        const chats = state.conversations.map( ( item ) => [ item.id, item.title, item.updated, item.project, item.progress, item.finish ] );
        const key = JSON.stringify( [ chats, state.projects, state.events.length, state.place, state.projectId, state.conversationId,
            state.session, state.progress, state.restore, folded, surface.sidebarHidden, site ] );

        if ( key === lastKey )
            return;

        // Opening one of a closed project's chats opens the project again.
        if ( state.place === 'chat' && state.conversationId !== lastChat )
        {
            lastChat = state.conversationId;

            const here = projectHere( state );

            if ( here !== null )
                closed.delete( here );
        }

        lastKey = key;
        renderTop( state, surface, folded );

        if ( folded !== lastFolded )
        {
            const label = folded ? 'Open the sidebar' : 'Fold the sidebar';

            lastFolded = folded;
            fold.title = label + ' (' + actions.shortcutLabel( 'B' ) + ')';
            fold.setAttribute( 'aria-label', label );
            fold.setAttribute( 'aria-expanded', folded ? 'false' : 'true' );
            renderFoot( folded );
        }
    }

    return { render, development };
}
