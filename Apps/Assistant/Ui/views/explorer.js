// The Project Explorer (AssistantProjects.md 4): the project as the tree's first row, and in it, as peers, its folder
// with its files beneath, folders first, each folder read from the session when it is opened, and its sessions (Todd,
// 2026-12-01: "The tree starts at the project level and then is the container for file assets and sessions"). The files Mila wrote
// carry a mark at the row's left, opening what Mila made; the person's own New folder and Rename; and while it shows,
// the session watches the root and the tree follows the disk. A view in a dock site, moved and folded from its head
// (section 5).

import { element, button, iconButton, setIcon, clear, stepMark } from '../dom.js';
import { explorerRoot, windowRunOf, milaFilesInRoot, projectChats, pathInRoot, activeChatId, isBusy, gitStatusOf, projectsWithin, projectState, projectStateHolding,
    conversationShowsExchange } from '../state.js';
import { stateDot } from './place-parts.js';
import { openViewMenu } from './view-menu.js';
import { sessionDetails } from '../format.js';

// Ignored files are shown, dimmed, until the person hides them (Todd's walk, 2026-12-07: src/ went from the tree mid-turn
// when Mila's .gitignore listed it, and nothing said why). Kept under a new name, so a choice made when hiding was the
// default does not carry over.
const hiddenKey = 'mila.explorer.ignoredHidden';

function readIgnored( storage )
{
    try
    {
        return storage.getItem( hiddenKey ) !== 'true';
    } catch {
        return true;
    }
}

function keepIgnored( storage, shown )
{
    try
    {
        storage.setItem( hiddenKey, shown ? 'false' : 'true' );
    } catch {
        // Not kept: ignored files are shown again next time.
    }
}

/** A name the person typed for a folder or file: one name, not a path. */
export function nameProblem( name )
{
    if ( name.length === 0 )
        return 'Give it a name.';

    if ( /[\\/]/.test( name ) )
        return 'A name cannot hold / or \\.';

    if ( name === '.' || name === '..' )
        return 'That name is taken by the folder itself.';

    return null;
}

function joined( folder, name )
{
    return folder.length === 0 ? name : folder + '/' + name;
}

/** The folders at a project's top that only Mila writes, which the person reaches through what they hold, not as files. */
const milaFolders = new Set( [ 'App', 'Data' ] );

// A chat's row is keyed apart from the folder's paths, which never begin with this.
const chatPathPrefix = '\u0001chat/';

/**
 * A folder's entries as the explorer lists them: the project's `App` and `Data` left out. The app is used, not browsed,
 * and `Data` holds Mila's records of the person's files, the files themselves listed beside it (Todd, 2026-12-12: "An
 * end user does not care about the project App directory with the app source"; "This is likely true about the Data
 * directory too"). Both stay on disk, with the project.
 */
export function listedEntries( path, entries )
{
    return path === '' ? entries.filter( ( entry ) => !( entry.kind === 'folder' && milaFolders.has( entry.name ) ) ) : entries;
}


export function createExplorerView( root, storage, actions )
{
    const head = element( 'div', 'explorer-head' );
    const icon = element( 'span', 'explorer-icon' );
    // The head names the view, and the project is named once, by the tree's first row, with its own name, not its
    // folder's (Todd, 2026-12-01: "Project" over "Hello World 2" read as the project's name).
    const title = element( 'div', 'explorer-title', 'Project Explorer' );
    const more = iconButton( 'quiet-icon view-more', 'more', 'More for the project', 'explorer-menu' );
    const rail = iconButton( 'quiet-icon explorer-rail', 'tree', 'Project Explorer', 'explorer-fold' );
    const tree = element( 'div', 'explorer-tree' );
    const empty = element( 'p', 'explorer-empty', 'Choose a project to see its files.' );
    const note = element( 'p', 'explorer-note' );

    // Per root: the folders the person opened, the root itself always.
    const opened = new Map();

    // Folders asked for and not yet listed again, so a render does not ask twice.
    const asked = new Set();

    // The roots whose Sessions, and whose project row, the person closed; open otherwise.
    const chatsClosed = new Set();
    const programsClosed = new Set();
    const heldClosed = new Set();

    // What the programs were last asked for at: the root, the tree's changes and whether a reply was under way, any of
    // which can make or remove one (AssistantProjects.md 4.6).
    let programsAsked = '';
    let gitAsked = '';
    const projectsClosed = new Set();

    // The sessions the person opened to their details, and those whose plan they opened, as root key and session id;
    // closed otherwise.
    const sessionsOpen = new Set();
    const plansOpen = new Set();

    // What the main view shows, as the explorer last saw it: when that changes, the row clicked before it is no longer
    // the one marked, and the file it shows is opened to in the tree.
    let lastShown = '';
    let pendingReveal = false;

    let showIgnored = readIgnored( storage );
    let editing = null;
    let selected = null;
    let watched = '';
    let lastChanged = 0;
    let lastKey = '';
    let lastTree = null;
    let drawing = false;
    let shownRoot = null;
    let wasShowing = false;
    let site = 'right';

    setIcon( icon, 'tree' );
    more.setAttribute( 'aria-haspopup', 'menu' );
    tree.setAttribute( 'role', 'tree' );
    tree.setAttribute( 'aria-label', 'Project Explorer' );
    head.append( icon, title, more );
    root.append( rail, head, tree, empty, note );

    const onMac = /Mac/.test( navigator.platform );
    const onLinux = /Linux/.test( navigator.platform );
    const fileManager = onMac ? 'Finder' : onLinux ? 'Files' : 'Explorer';

    function openFolders( key )
    {
        if ( !opened.has( key ) )
            opened.set( key, new Set( [ '' ] ) );

        return opened.get( key );
    }

    function ask( shown, path, start = 0 )
    {
        const asking = shown.key + '\u0000' + path + '\u0000' + start;

        if ( asked.has( asking ) )
            return;

        asked.add( asking );
        actions.send( { type: 'project.tree', ...shown.request, path, start, ignored: showIgnored } );
    }

    function forget( shown, path )
    {
        for ( const asking of Array.from( asked ) )
        {
            if ( asking.startsWith( shown.key + '\u0000' + path + '\u0000' ) )
                asked.delete( asking );
        }
    }

    /** Each of @p paths the tree holds a listing of, asked for again from its first page. */
    function refresh( shown, held, paths )
    {
        for ( const path of paths )
        {
            forget( shown, path );

            if ( held.folders[ path ] !== undefined )
                ask( shown, path );
        }
    }

    function rerender()
    {
        lastKey = '';
        actions.rerender();
    }

    // ---- What the person does -----------------------------------------------------------------------------------

    function toggleFolder( path )
    {
        const folders = openFolders( shownRoot.key );

        if ( folders.has( path ) )
        {
            for ( const each of Array.from( folders ) )
            {
                if ( each === path || each.startsWith( path + '/' ) )
                    folders.delete( each );
            }
        }
        else
        {
            folders.add( path );
        }

        rerender();
    }

    function openFile( path )
    {
        const mila = milaFilesInRoot( actions.getState(), shownRoot ).get( path.toLowerCase() );

        selected = path;

        if ( mila !== undefined )
            actions.openCreation( mila.conversation, { path: mila.path } );
        else
            actions.send( { type: 'project.file_open', ...shownRoot.request, path } );
    }

    function startEditing( kind, path, value )
    {
        editing = { kind, path, value: value ?? ( kind === 'rename' ? path.split( '/' ).pop() : '' ), fresh: true };

        if ( kind === 'new_folder' )
            openFolders( shownRoot.key ).add( path );

        rerender();
    }

    function finishEditing( value )
    {
        const was = editing;

        editing = null;

        if ( was === null || shownRoot === null )
            return;

        // A chat's name is the person's own; an empty one keeps the chat's name (Todd, 2026-12-13: "We still cannot
        // name a chat!").
        if ( was.kind === 'chat_rename' )
        {
            const title = value.trim();

            if ( title.length > 0 && title !== was.value )
                actions.send( { type: 'conversation.rename', id: was.path.slice( chatPathPrefix.length ), title } );

            rerender();

            return;
        }

        const name = value.trim();
        const current = was.kind === 'rename' ? was.path.split( '/' ).pop() : null;

        if ( name === current || ( was.kind === 'new_folder' && name.length === 0 ) )
        {
            rerender();

            return;
        }

        const problem = nameProblem( name );

        if ( problem !== null )
        {
            actions.dispatch( { type: 'project.file_done', ...shownRoot.request, action: was.kind, path: was.path, name, problem } );
            rerender();

            return;
        }

        actions.send( { type: 'project.file_action', ...shownRoot.request, action: was.kind, path: was.path, name } );
        rerender();
    }

    function reveal( path )
    {
        actions.send( { type: 'project.reveal', ...shownRoot.request, path } );
    }

    // The session asks the person before a build it has not been granted runs (AssistantProjects.md 4.6.1).
    function runProgram( path )
    {
        actions.send( { type: 'project.run_program', ...shownRoot.request, path } );
    }

    /** A chat's row named in place, as a file's is. */
    function renameChat( row )
    {
        const item = actions.getState().conversations.find( ( candidate ) => candidate.id === row.dataset.identifier );

        if ( item !== undefined )
            startEditing( 'chat_rename', chatPathPrefix + item.id, item.named === false ? '' : item.title );
    }

    function rowMenu( row, at )
    {
        if ( row.dataset.kind === 'chat' )
        {
            openViewMenu( root, row, [ { label: 'Rename', choose: () => renameChat( row ) } ], at );

            return;
        }

        if ( row.dataset.kind === 'program' )
        {
            const program = row.dataset.program;

            openViewMenu( root, row, [ { label: 'Run', choose: () => runProgram( program ) },
                { label: 'Show in ' + fileManager, choose: () => reveal( program ) } ], at );

            return;
        }

        const path = row.dataset.path;
        const folder = row.dataset.kind === 'folder';
        const writable = shownRoot.access === 'read_write';
        const items = [];

        if ( folder )
            items.push( { label: openFolders( shownRoot.key ).has( path ) ? 'Close' : 'Open', choose: () => toggleFolder( path ) } );
        else if ( row.dataset.kind === 'file' )
            items.push( { label: 'Open', choose: () => openFile( path ) } );

        if ( folder && writable )
            items.push( { label: 'New folder', choose: () => startEditing( 'new_folder', path ) } );

        // The project's own folder is not renamed here: the project would lose it (AssistantProjects.md 2.2).
        if ( writable && path.length > 0 )
            items.push( { label: 'Rename', choose: () => startEditing( 'rename', path ) } );

        items.push( { label: 'Show in ' + fileManager, choose: () => reveal( path ) }, null,
            { label: 'Ask Mila about this', choose: () => actions.askAbout( path ) } );

        openViewMenu( root, row.querySelector( '.explorer-row-more' ) ?? row, items, at );
    }

    // The panel goes where the Navigator is, so it has no *Move to* of its own (Todd's walk 22, 2026-11-30).
    function headMenu()
    {
        const items = [ { label: 'Show ignored files', checked: showIgnored, choose: toggleIgnored } ];

        if ( shownRoot !== null && shownRoot.access === 'read_write' )
            items.push( { label: 'New folder', choose: () => startEditing( 'new_folder', '' ) } );

        if ( shownRoot !== null )
            items.push( { label: 'Show in ' + fileManager, choose: () => reveal( '' ) } );

        openViewMenu( root, more, items );
    }

    function toggleChats()
    {
        if ( chatsClosed.has( shownRoot.key ) )
            chatsClosed.delete( shownRoot.key );
        else
            chatsClosed.add( shownRoot.key );

        rerender();
    }

    function sessionKey( identifier )
    {
        return shownRoot.key + '|' + identifier;
    }

    function toggleSession( identifier )
    {
        const key = sessionKey( identifier );

        if ( sessionsOpen.has( key ) )
            sessionsOpen.delete( key );
        else
            sessionsOpen.add( key );

        rerender();
    }

    function togglePlan( identifier )
    {
        const key = sessionKey( identifier );

        if ( plansOpen.has( key ) )
            plansOpen.delete( key );
        else
            plansOpen.add( key );

        rerender();
    }

    function toggleProject()
    {
        if ( projectsClosed.has( shownRoot.key ) )
            projectsClosed.delete( shownRoot.key );
        else
            projectsClosed.add( shownRoot.key );

        rerender();
    }

    function showProjectPage()
    {
        selected = null;
        actions.focusProject( shownRoot.project );
    }

    function toggleIgnored()
    {
        showIgnored = !showIgnored;
        keepIgnored( storage, showIgnored );
        asked.clear();
        rerender();
    }

    root.addEventListener( 'click', ( event ) =>
    {
        const target = event.target.closest( '[data-action]' );

        if ( target === null || !root.contains( target ) || event.target.closest( 'input' ) !== null )
            return;

        const action = target.dataset.action;

        if ( action === 'explorer-fold' )
        {
            actions.foldView( 'explorer' );

            return;
        }

        if ( action === 'explorer-menu' )
        {
            headMenu();

            return;
        }

        const row = target.closest( '.explorer-row' );

        if ( shownRoot === null || row === null )
            return;

        if ( action === 'explorer-row-more' )
        {
            event.stopPropagation();
            rowMenu( row, null );

            return;
        }

        if ( action === 'explorer-program-end' )
        {
            event.stopPropagation();
            actions.send( { type: 'program.end', run: Number( target.dataset.run ) } );

            return;
        }

        if ( action === 'explorer-more-entries' )
        {
            ask( shownRoot, row.dataset.path, Number( row.dataset.start ) );

            return;
        }

        if ( action === 'explorer-chats' )
        {
            toggleChats();

            return;
        }

        if ( action === 'explorer-programs' )
        {
            if ( programsClosed.has( shownRoot.key ) )
                programsClosed.delete( shownRoot.key );
            else
                programsClosed.add( shownRoot.key );

            rerender();

            return;
        }

        if ( action === 'explorer-held' )
        {
            if ( heldClosed.has( shownRoot.key ) )
                heldClosed.delete( shownRoot.key );
            else
                heldClosed.add( shownRoot.key );

            rerender();

            return;
        }

        // A click selects a program or a project held here, as a file manager's does; a double click or Enter runs the
        // program or brings the project into focus. Marked in place, not redrawn, so a double click's second click lands on the row
        // its first did.
        if ( action === 'explorer-program' || action === 'explorer-held-project' )
        {
            selected = row.dataset.path;

            for ( const marked of tree.querySelectorAll( '.explorer-row.selected' ) )
                marked.classList.remove( 'selected' );

            row.classList.add( 'selected' );

            // A project held here shows its page, as a click in the Workspace Explorer does, the explorer staying on the
            // project that holds it (Todd, 2026-12-16: a click that did nothing was not as the Workspace Explorer's).
            if ( action === 'explorer-held-project' && shownRoot !== null )
                actions.previewProject( row.dataset.identifier, shownRoot.project );

            return;
        }

        // The project's row: its arrow folds what it holds, the rest of it brings the project into focus.
        if ( action === 'explorer-project-toggle' )
        {
            event.stopPropagation();
            toggleProject();

            return;
        }

        if ( action === 'explorer-project' )
        {
            showProjectPage();

            return;
        }

        if ( action === 'explorer-plan-toggle' )
        {
            togglePlan( row.dataset.identifier );

            return;
        }

        // A step opens its session where the step began (Todd, 2026-12-01: "There is no index into the session").
        if ( action === 'explorer-step' )
        {
            actions.openConversationAt( row.dataset.identifier, Number( row.dataset.step ) );

            return;
        }

        // The arrow opens a session's details; the rest of its row opens the session.
        if ( action === 'explorer-session-toggle' )
        {
            event.stopPropagation();
            toggleSession( row.dataset.identifier );

            return;
        }

        if ( action === 'explorer-chat' )
        {
            actions.openConversation( row.dataset.identifier );

            return;
        }

        if ( action === 'explorer-session-note' )
        {
            actions.focusProject( row.dataset.project );

            return;
        }

        if ( action !== 'explorer-row' )
            return;

        selected = row.dataset.path;

        if ( row.dataset.kind === 'folder' )
            toggleFolder( row.dataset.path );
        else if ( row.dataset.kind === 'file' )
            openFile( row.dataset.path );
        else
            rerender();
    } );

    root.addEventListener( 'contextmenu', ( event ) =>
    {
        const row = event.target.closest( '.explorer-row' );

        const kind = row?.dataset.kind;

        if ( row === null || shownRoot === null || ( kind !== 'folder' && kind !== 'file' && kind !== 'program' && kind !== 'chat' )
            || event.target.closest( 'input' ) !== null )
            return;

        event.preventDefault();
        rowMenu( row, { x: event.clientX, y: event.clientY } );
    } );

    root.addEventListener( 'dblclick', ( event ) =>
    {
        const held = event.target.closest( '.explorer-held-project' );

        if ( held !== null )
        {
            event.preventDefault();
            actions.focusProjectWithExplorer( held.dataset.identifier );

            return;
        }

        const row = event.target.closest( '.explorer-program' );

        // A double click on End ends the program and never starts it again.
        if ( row === null || shownRoot === null || event.target.closest( '.explorer-program-end' ) !== null )
            return;

        event.preventDefault();
        runProgram( row.dataset.program );
    } );

    tree.addEventListener( 'keydown', ( event ) =>
    {
        const input = event.target.closest( 'input' );

        if ( input !== null )
        {
            if ( event.key === 'Enter' )
            {
                event.preventDefault();
                finishEditing( input.value );
            }
            else if ( event.key === 'Escape' )
            {
                event.preventDefault();
                event.stopPropagation();
                editing = null;
                rerender();
            }

            return;
        }

        const row = event.target.closest( '.explorer-row' );

        // Enter on End is its own click.
        if ( row === null || shownRoot === null || event.target.closest( '.explorer-program-end' ) !== null )
            return;

        const kind = row.dataset.kind;
        const inTree = kind === 'folder' || kind === 'file';

        if ( event.key === 'F2' && shownRoot.access === 'read_write' && inTree && row.dataset.path.length > 0 )
        {
            event.preventDefault();
            startEditing( 'rename', row.dataset.path );
        }
        else if ( event.key === 'F2' && kind === 'chat' )
        {
            event.preventDefault();
            renameChat( row );
        }
        else if ( ( event.key === 'ContextMenu' || ( event.shiftKey && event.key === 'F10' ) ) && ( inTree || kind === 'program' || kind === 'chat' ) )
        {
            event.preventDefault();
            rowMenu( row, null );
        }
        else if ( event.key === 'Enter' && kind === 'program' )
        {
            event.preventDefault();
            runProgram( row.dataset.program );
        }
        else if ( event.key === 'Enter' && kind === 'held-project' )
        {
            event.preventDefault();
            actions.focusProjectWithExplorer( row.dataset.identifier );
        }
        else if ( event.key === 'Enter' || event.key === ' ' )
        {
            event.preventDefault();
            row.click();
        }
        else if ( ( event.key === 'ArrowRight' || event.key === 'ArrowLeft' ) && kind === 'held' )
        {
            if ( heldClosed.has( shownRoot.key ) !== ( event.key === 'ArrowLeft' ) )
                return;

            event.preventDefault();
            row.click();
        }
        else if ( ( event.key === 'ArrowRight' || event.key === 'ArrowLeft' ) && ( kind === 'folder' || kind === 'group' || kind === 'chat' || kind === 'plan' || kind === 'project' ) )
        {
            const open = kind === 'project' ? !projectsClosed.has( shownRoot.key )
                : kind === 'group' ? !chatsClosed.has( shownRoot.key )
                : kind === 'chat' ? sessionsOpen.has( sessionKey( row.dataset.identifier ) )
                : kind === 'plan' ? plansOpen.has( sessionKey( row.dataset.identifier ) ) : openFolders( shownRoot.key ).has( row.dataset.path );

            if ( open !== ( event.key === 'ArrowRight' ) )
            {
                event.preventDefault();

                if ( kind === 'project' )
                    toggleProject();
                else if ( kind === 'group' )
                    toggleChats();
                else if ( kind === 'chat' )
                    toggleSession( row.dataset.identifier );
                else if ( kind === 'plan' )
                    togglePlan( row.dataset.identifier );
                else
                    toggleFolder( row.dataset.path );
            }
        }
        else if ( event.key === 'ArrowDown' || event.key === 'ArrowUp' )
        {
            const rows = Array.from( tree.querySelectorAll( '.explorer-row[data-kind]' ) );
            const next = rows[ rows.indexOf( row ) + ( event.key === 'ArrowDown' ? 1 : -1 ) ];

            if ( next !== undefined )
            {
                event.preventDefault();
                next.focus();
            }
        }
    } );

    // A rename or a new folder's name is kept when the person clicks away from it, as a file manager keeps it; a
    // redraw, which replaces the field, is not the person leaving it.
    tree.addEventListener( 'focusout', ( event ) =>
    {
        const input = event.target.closest( 'input' );

        if ( input !== null && editing !== null && !drawing )
            finishEditing( input.value );
    } );

    // ---- Drawing ------------------------------------------------------------------------------------------------

    function nameInput( value, label )
    {
        const input = element( 'input', 'explorer-input' );

        input.type = 'text';
        input.value = value;
        input.spellcheck = false;
        input.setAttribute( 'aria-label', label );

        return input;
    }

    function row( entry, path, depth, state, mila, folders )
    {
        const line = element( 'div', 'explorer-row' );
        const folder = entry.kind === 'folder';
        const open = folder && folders.has( path );
        const arrow = element( 'span', 'explorer-arrow' );
        const kind = element( 'span', 'explorer-kind' );
        const shown = state.creation?.request;

        line.dataset.action = 'explorer-row';
        line.dataset.path = path;
        line.style.setProperty( '--depth', String( depth ) );
        line.tabIndex = 0;
        line.setAttribute( 'role', 'treeitem' );
        line.setAttribute( 'aria-level', String( depth + 1 ) );

        if ( entry.kind === 'folder' || entry.kind === 'file' )
            line.dataset.kind = entry.kind;

        if ( folder )
        {
            line.setAttribute( 'aria-expanded', open ? 'true' : 'false' );
            setIcon( arrow, open ? 'chevronDown' : 'chevronRight' );
        }

        // A file's status sits at its left, before its icon: the person's own git status, never Mila's history's (4.1).
        const status = element( 'span', 'explorer-status' );
        const change = shownRoot === null || entry.kind === 'link' ? null : gitStatusOf( state, shownRoot.key, path );

        // Visual Studio's marks, which the person reads every day in its Solution Explorer (Todd, 2026-12-08): a red
        // tick for a changed file, a green plus for a new one.
        if ( change !== null )
        {
            setIcon( status, change === 'new' ? 'plus' : 'check' );
            status.dataset.git = change;
            status.title = change === 'new' ? 'New since the last commit' : 'Changed since the last commit';
            status.setAttribute( 'aria-label', change === 'new' ? 'New' : 'Changed' );
        }

        setIcon( kind, folder ? ( open ? 'folderOpen' : 'folder' ) : 'document' );
        line.append( arrow, status, kind );

        if ( editing !== null && editing.kind === 'rename' && editing.path === path )
        {
            line.append( nameInput( editing.value, 'New name' ) );

            return line;
        }

        line.append( element( 'span', 'explorer-name', entry.name ) );
        line.title = entry.kind === 'link' ? entry.name + ' · a link, not followed' : path;

        if ( entry.ignored )
            line.classList.add( 'ignored' );

        if ( entry.kind === 'link' )
            line.classList.add( 'link' );

        // A file Mila wrote carries no mark of it (Todd, 2026-12-08: "No one cares about that level of detail"); it is
        // still the file the drawer shows when opened from Mila's line.
        const written = !folder ? mila.get( path.toLowerCase() ) : undefined;

        // Marked while it is the file the drawer shows, as the open chat is in the sidebar.
        const inDrawer = shown !== undefined && shown !== null && ( shown.type === 'project.file_open' ? shown.path === path
            : written !== undefined && shown.conversation_id === written.conversation && shown.path === written.path );

        if ( inDrawer )
            line.setAttribute( 'aria-current', 'page' );
        else if ( selected === path )
            line.classList.add( 'selected' );

        if ( entry.kind !== 'link' )
        {
            const rowMore = iconButton( 'quiet-icon explorer-row-more', 'more', 'More for ' + entry.name, 'explorer-row-more' );

            rowMore.tabIndex = -1;
            line.append( rowMore );
        }

        return line;
    }

    function noteRow( text, depth, path, className )
    {
        const line = element( 'div', 'explorer-row explorer-note-row' + ( className ? ' ' + className : '' ) );

        line.dataset.path = path;
        line.style.setProperty( '--depth', String( depth ) );
        line.append( element( 'span', 'explorer-name', text ) );

        return line;
    }

    function newFolderRow( depth, path )
    {
        const line = element( 'div', 'explorer-row' );
        const kind = element( 'span', 'explorer-kind' );

        line.dataset.path = path;
        line.style.setProperty( '--depth', String( depth ) );
        setIcon( kind, 'folder' );
        line.append( element( 'span', 'explorer-arrow' ), element( 'span', 'explorer-status' ), kind, nameInput( editing.value, 'New folder name' ) );

        return line;
    }

    /**
     * The project, the tree's first row, holding its folder and its sessions: its own name, open by default. Its arrow
     * folds what it holds and the rest of it brings the project into focus, which marks it.
     */
    function projectRow( shown, state )
    {
        const line = element( 'div', 'explorer-row explorer-root' );
        const arrow = element( 'span', 'explorer-arrow' );
        const kind = element( 'span', 'explorer-kind' );
        const open = !projectsClosed.has( shown.key );

        line.dataset.action = 'explorer-project';
        line.dataset.kind = 'project';
        line.dataset.path = '\u0001project';
        line.tabIndex = 0;
        line.title = shown.name;
        line.setAttribute( 'role', 'treeitem' );
        line.setAttribute( 'aria-level', '1' );
        line.setAttribute( 'aria-expanded', open ? 'true' : 'false' );
        arrow.dataset.action = 'explorer-project-toggle';
        setIcon( arrow, open ? 'chevronDown' : 'chevronRight' );
        setIcon( kind, 'projects' );

        // Its state, as the Workspace Explorer marks it: open, the projects it holds show their own; folded, theirs too.
        const status = element( 'span', 'explorer-status' );
        const standing = open ? projectState( state, shown.project ) : projectStateHolding( state, shown.project );

        if ( standing === 'waiting' || standing === 'active' )
            status.append( stateDot( standing ) );

        line.append( arrow, status, kind, element( 'span', 'explorer-name', shown.name ) );

        if ( state.place === 'project' && state.projectId === shown.project && state.creation === null && !chatShown( state ) )
            line.setAttribute( 'aria-current', 'page' );

        return line;
    }

    /** Whether the main area shows a chat, alone or risen over the place. */
    function chatShown( state )
    {
        return state.creation === null && ( state.place === 'chat' || conversationShowsExchange( state ) );
    }

    /**
     * The project's folder, in the project beside its sessions: the folder's own name, open by default, with its path and
     * what Mila may do in it on hover; a folder Mila may only read says so on the row.
     */
    function folderRow( shown, state, folders )
    {
        // Named *Files*, not by the folder's own name, which is usually the project's and read as the project twice (Todd's
        // review, 2026-12-10: "the Project name and folder view are the same"); the folder's path is on hover.
        const line = row( { name: 'Files', kind: 'folder', ignored: false }, '', 1, state, new Map(), folders );
        const writable = shown.access === 'read_write';

        line.classList.add( 'explorer-folder-root' );
        line.title = shown.path + '\n' + ( writable ? 'Mila can read and write it' : 'Mila can read it' );

        if ( !writable )
            line.querySelector( '.explorer-name' )?.after( element( 'span', 'explorer-count', 'Read only' ) );

        return line;
    }

    /**
     * The programs the project's build made, newest first, under its sessions (AssistantProjects.md 4.6): each runs in a
     * terminal window of its own on a double click, Enter or its menu's *Run*, never on a single click. Not drawn while
     * there are none.
     */
    function programRows( shown, state, out )
    {
        const programs = state.programs !== null && state.programs.key === shown.key ? state.programs.items : [];

        if ( programs.length === 0 )
            return;

        const open = !programsClosed.has( shown.key );
        const group = element( 'div', 'explorer-row explorer-group' );
        const arrow = element( 'span', 'explorer-arrow' );
        const kind = element( 'span', 'explorer-kind' );

        group.dataset.action = 'explorer-programs';
        group.dataset.kind = 'programs';
        group.dataset.path = '\u0001programs';
        group.style.setProperty( '--depth', '1' );
        group.tabIndex = 0;
        group.setAttribute( 'role', 'treeitem' );
        group.setAttribute( 'aria-level', '2' );
        group.setAttribute( 'aria-expanded', open ? 'true' : 'false' );
        setIcon( arrow, open ? 'chevronDown' : 'chevronRight' );
        setIcon( kind, 'play' );
        group.append( arrow, element( 'span', 'explorer-status' ), kind, element( 'span', 'explorer-name', 'Programs' ) );
        out.push( group );

        if ( !open )
            return;

        for ( const program of programs )
        {
            const line = element( 'div', 'explorer-row explorer-program' );
            const icon = element( 'span', 'explorer-kind' );

            line.dataset.action = 'explorer-program';
            line.dataset.kind = 'program';
            line.dataset.path = '\u0001program/' + program.path;
            line.dataset.program = program.path;
            line.style.setProperty( '--depth', '2' );
            line.tabIndex = 0;
            line.setAttribute( 'role', 'treeitem' );
            line.setAttribute( 'aria-level', '3' );
            line.title = program.path;
            setIcon( icon, 'document' );
            line.append( element( 'span', 'explorer-arrow' ), element( 'span', 'explorer-status' ), icon,
                element( 'span', 'explorer-name', program.name ) );

            // A program with a window running beside Mila ends here, on its own row (Apps/AssistantWindowPrograms.md 5).
            const going = windowRunOf( state, shown.key, program.path );

            if ( going !== undefined )
            {
                const end = button( 'setup-button explorer-program-end', 'End ' + program.name, 'explorer-program-end' );

                end.dataset.run = String( going.run );
                line.append( end );
            }

            if ( selected === line.dataset.path )
                line.classList.add( 'selected' );

            out.push( line );
        }
    }

    /**
     * The projects this one holds, by name, first under it and drawn only while there are any (Todd's review, 2026-12-10:
     * "The Project Explorer is missing its "Projects""): a click selects one, and a double click or Enter opens it, as in
     * the Workspace Explorer (AssistantWorkspaceNodes.md 5.1).
     */
    function heldProjectRows( shown, state, out )
    {
        const held = projectsWithin( state, shown.project ).slice()
            .sort( ( left, right ) => left.name.localeCompare( right.name, undefined, { sensitivity: 'base' } ) );

        if ( held.length === 0 )
            return;

        const open = !heldClosed.has( shown.key );
        const group = element( 'div', 'explorer-row explorer-group' );
        const arrow = element( 'span', 'explorer-arrow' );
        const kind = element( 'span', 'explorer-kind' );

        group.dataset.action = 'explorer-held';
        group.dataset.kind = 'held';
        group.dataset.path = '\u0001projects';
        group.style.setProperty( '--depth', '1' );
        group.tabIndex = 0;
        group.setAttribute( 'role', 'treeitem' );
        group.setAttribute( 'aria-level', '2' );
        group.setAttribute( 'aria-expanded', open ? 'true' : 'false' );
        setIcon( arrow, open ? 'chevronDown' : 'chevronRight' );
        setIcon( kind, 'projects' );
        group.append( arrow, element( 'span', 'explorer-status' ), kind, element( 'span', 'explorer-name', 'Projects' ) );
        out.push( group );

        if ( !open )
            return;

        for ( const project of held )
        {
            const line = element( 'div', 'explorer-row explorer-held-project' );
            const status = element( 'span', 'explorer-status' );
            const icon = element( 'span', 'explorer-kind' );
            const standing = projectStateHolding( state, project.id );

            line.dataset.action = 'explorer-held-project';
            line.dataset.kind = 'held-project';
            line.dataset.identifier = project.id;
            line.dataset.path = '\u0001project/' + project.id;
            line.style.setProperty( '--depth', '2' );
            line.tabIndex = 0;
            line.title = project.name;
            line.setAttribute( 'role', 'treeitem' );
            line.setAttribute( 'aria-level', '3' );

            // Its state, waiting on the person or under way, as the Workspace Explorer marks it.
            if ( standing === 'waiting' || standing === 'active' )
                status.append( stateDot( standing ) );

            setIcon( icon, 'projects' );
            line.append( element( 'span', 'explorer-arrow' ), status, icon, element( 'span', 'explorer-name', project.name ) );

            if ( selected === line.dataset.path || ( state.place === 'preview' && state.previewId === project.id ) )
                line.classList.add( 'selected' );

            out.push( line );
        }
    }

    /** The chats that talked in the project, newest first, beside its folder: each opens as its row in the Navigator's lists does. */
    function chatRows( shown, state, out )
    {
        const chats = projectChats( state, shown.project );
        const open = !chatsClosed.has( shown.key );
        const group = element( 'div', 'explorer-row explorer-group' );
        const arrow = element( 'span', 'explorer-arrow' );
        const kind = element( 'span', 'explorer-kind' );

        group.dataset.action = 'explorer-chats';
        group.dataset.kind = 'group';
        group.dataset.path = '\u0001chats';
        group.style.setProperty( '--depth', '1' );
        group.tabIndex = 0;
        group.setAttribute( 'role', 'treeitem' );
        group.setAttribute( 'aria-level', '2' );
        group.setAttribute( 'aria-expanded', open ? 'true' : 'false' );
        setIcon( arrow, open ? 'chevronDown' : 'chevronRight' );
        setIcon( kind, 'chats' );
        // The chats that talked in the project (Todd, 2026-12-15: "Chats" is correct now).
        // No count (Todd's review, 2026-12-10: "please remove the session count in the Sessions").
        group.append( arrow, element( 'span', 'explorer-status' ), kind, element( 'span', 'explorer-name', 'Chats' ) );
        out.push( group );

        if ( !open )
            return;

        if ( chats.length === 0 )
            out.push( noteRow( 'None yet', 2, '\u0001chats/', 'quiet' ) );

        const project = state.projects.find( ( candidate ) => candidate.id === shown.project ) ?? null;

        for ( const item of chats )
        {
            const line = element( 'div', 'explorer-row explorer-chat' );
            const sessionArrow = element( 'span', 'explorer-arrow' );
            const icon = element( 'span', 'explorer-kind' );
            const detailsOpen = sessionsOpen.has( sessionKey( item.id ) );

            line.dataset.action = 'explorer-chat';
            line.dataset.kind = 'chat';
            line.dataset.identifier = item.id;
            line.dataset.path = chatPathPrefix + item.id;
            line.style.setProperty( '--depth', '2' );
            line.tabIndex = 0;
            line.title = item.title;
            line.setAttribute( 'role', 'treeitem' );
            line.setAttribute( 'aria-level', '3' );
            line.setAttribute( 'aria-expanded', detailsOpen ? 'true' : 'false' );
            sessionArrow.dataset.action = 'explorer-session-toggle';
            sessionArrow.title = detailsOpen ? 'Hide what it did' : 'Show what it did';
            setIcon( sessionArrow, detailsOpen ? 'chevronDown' : 'chevronRight' );
            setIcon( icon, 'chats' );
            line.append( sessionArrow, element( 'span', 'explorer-status' ), icon );

            if ( editing !== null && editing.kind === 'chat_rename' && editing.path === line.dataset.path )
                line.append( nameInput( editing.value, 'Name of this chat' ) );
            else
                line.append( element( 'span', 'explorer-name', item.title ) );

            // The chat shown is marked, alone or over its project; the active one keeps its own mark below (Todd,
            // 2026-12-16: a click on a chat left the mark on the project).
            if ( chatShown( state ) && item.id === state.conversationId )
                line.setAttribute( 'aria-current', 'page' );

            // The chat Mila is active in (AssistantInterface.md 4.7): its icon teal, its name in the active style.
            if ( item.id === activeChatId( state ) )
            {
                line.classList.add( 'active-chat' );
                line.title = item.title + ' · Active';
            }

            out.push( line );

            if ( detailsOpen )
                sessionDetailRows( item, project, isBusy( state ) && item.id === activeChatId( state ), out );
        }
    }

    /**
     * What a session did, under its row (Todd, 2026-12-01: "Can we see 'plans', etc"): its plan, folded until the person
     * opens it, and a note of it waiting for them. A step that has begun opens the session where it began; one not yet
     * begun has nowhere to open, and is not drawn as if it had. Its step in progress spins while the session is working.
     */
    function sessionDetailRows( item, project, working, out )
    {
        const base = '\u0001chat/' + item.id + '/';
        const details = sessionDetails( item, project, plansOpen.has( sessionKey( item.id ) ) );

        // A session's row is at depth 2, in the project's Sessions; its details' depths count from it.
        const sessionDepth = 2;

        if ( details.length === 0 )
            out.push( noteRow( 'Nothing recorded yet', sessionDepth + 1, base, 'quiet' ) );

        for ( const detail of details )
        {
            const line = element( 'div', 'explorer-row explorer-detail ' + detail.className );
            const arrow = element( 'span', 'explorer-arrow' );
            const depth = sessionDepth + detail.depth;

            line.dataset.identifier = item.id;
            line.dataset.path = base + detail.key;
            line.style.setProperty( '--depth', String( depth ) );
            const kind = element( 'span', 'explorer-kind' );

            if ( detail.status !== undefined )
                kind.append( stepMark( detail.status, working ) );

            line.append( arrow, element( 'span', 'explorer-status' ), kind, element( 'span', 'explorer-name', detail.text ) );

            if ( detail.title )
                line.title = detail.title;

            if ( detail.toggle === 'plan' )
            {
                line.dataset.action = 'explorer-plan-toggle';
                line.dataset.kind = 'plan';
                line.tabIndex = 0;
                line.setAttribute( 'role', 'treeitem' );
                line.setAttribute( 'aria-level', String( depth + 1 ) );
                line.setAttribute( 'aria-expanded', detail.open ? 'true' : 'false' );
                setIcon( arrow, detail.open ? 'chevronDown' : 'chevronRight' );
            }
            else if ( detail.opens )
            {
                line.dataset.action = 'explorer-step';
                line.dataset.kind = 'step';
                line.dataset.step = String( detail.step );
                line.tabIndex = 0;
                line.setAttribute( 'role', 'treeitem' );
                line.setAttribute( 'aria-level', String( depth + 1 ) );
            }
            else if ( detail.note )
            {
                line.dataset.action = 'explorer-session-note';
                line.dataset.kind = 'note';
                line.dataset.project = project.id;
                line.tabIndex = 0;
                line.setAttribute( 'role', 'treeitem' );
                line.setAttribute( 'aria-level', String( depth + 1 ) );
            }

            out.push( line );
        }
    }

    /** A folder's rows and those of every folder open beneath it, asking for each that is not listed yet. */
    function rowsOf( shown, state, mila, folders, path, depth, out )
    {
        const listing = state.tree !== null && state.tree.key === shown.key ? state.tree.folders[ path ] : undefined;

        if ( editing !== null && editing.kind === 'new_folder' && editing.path === path )
            out.push( newFolderRow( depth, path ) );

        if ( listing === undefined || listing.ignored !== showIgnored )
        {
            ask( shown, path );

            if ( listing === undefined )
            {
                out.push( noteRow( 'Reading…', depth, path, 'reading' ) );

                return;
            }
        }

        if ( listing.problem !== null )
        {
            out.push( noteRow( listing.problem, depth, path, 'problem' ) );

            return;
        }

        for ( const entry of listedEntries( path, listing.entries ) )
        {
            const child = joined( path, entry.name );

            out.push( row( entry, child, depth, state, mila, folders ) );

            if ( entry.kind === 'folder' && folders.has( child ) )
                rowsOf( shown, state, mila, folders, child, depth + 1, out );
        }

        if ( listing.total > listing.entries.length )
        {
            const rest = listing.total - listing.entries.length;
            const line = noteRow( 'Show ' + rest + ' more', depth, path, 'more' );

            line.dataset.action = 'explorer-more-entries';
            line.dataset.start = String( listing.entries.length );
            line.tabIndex = 0;
            out.push( line );
        }
    }

    /** Which folders the session watches: those open, while the explorer shows; none otherwise (4.4). */
    function watch( shown, showing )
    {
        const folders = shown !== null && showing ? Array.from( openFolders( shown.key ) ).sort() : [];
        const wanted = shown === null || folders.length === 0 ? '' : JSON.stringify( [ shown.key, folders ] );

        if ( wanted === watched )
            return;

        if ( wanted === '' )
            actions.send( { type: 'project.watch', ...( shown?.request ?? {} ), folders: [] } );
        else
            actions.send( { type: 'project.watch', ...shown.request, folders } );

        watched = wanted;
    }

    function render( state, surface )
    {
        const layout = surface.layout;

        site = layout.views.explorer;

        const folded = layout.sites[ site ].folded && !surface.narrow;
        const showing = !folded && ( !surface.narrow || surface.overlay === site );
        const shown = explorerRoot( state );

        // A change of root starts the tree again; the folders the person opened in each root are kept for the session.
        // Every folder is asked for again: the state holds one root's tree, so a root shown before was replaced by the
        // one between, and an ask remembered from then would leave its folders "Reading..." (Todd, 2026-12-16, Ants).
        if ( ( shown?.key ?? null ) !== ( shownRoot?.key ?? null ) )
        {
            editing = null;
            selected = null;
            asked.clear();
        }

        shownRoot = shown;

        // The explorer follows the main view (Todd, 2026-12-01: "When the focus changes the Explorer must update"): what
        // it shows is the row marked, so a row clicked before is no longer, and a file shown has its folders opened to it.
        const mainView = JSON.stringify( [ state.place, state.projectId ?? null, state.conversationId ?? null, state.creation?.request ?? null ] );
        let reveal = false;

        if ( mainView !== lastShown )
        {
            lastShown = mainView;
            selected = null;
            reveal = shown !== null && openToShownFile( shown, state );
        }

        const held = shown !== null && state.tree !== null && state.tree.key === shown.key ? state.tree : null;

        // Read again what is held: every open folder when the explorer shows again, since it was not watched while
        // hidden, and each folder the session says changed.
        if ( showing && !wasShowing )
        {
            asked.clear();

            if ( held !== null )
                refresh( shown, held, Array.from( openFolders( shown.key ) ) );
        }

        wasShowing = showing;

        if ( held !== null && held.changed.serial !== lastChanged )
        {
            lastChanged = held.changed.serial;
            refresh( shown, held, held.changed.paths );
        }

        watch( shown, showing );

        // A build makes or removes a program: asked again when the root shows, its tree changes or a reply ends.
        const programsWanted = shown === null || !showing ? ''
            : JSON.stringify( [ shown.key, held?.changed.serial ?? 0, state.session?.busy === true ] );

        if ( programsWanted !== '' && programsWanted !== programsAsked )
            actions.send( { type: 'project.programs', ...shown.request } );

        programsAsked = programsWanted;

        // The person's git status changes as the files do, so it is asked at the same moments as the programs (4.1).
        if ( programsWanted !== '' && programsWanted !== gitAsked )
            actions.send( { type: 'project.git_status', ...shown.request } );

        gitAsked = programsWanted;

        const key = JSON.stringify( [ shown, folded, showing, site, showIgnored, editing === null ? null : [ editing.kind, editing.path ],
            selected, state.creation?.request ?? null,
            state.conversations.map( ( item ) => [ item.id, item.title, item.project, item.wrote?.length ?? 0,
                ( item.plan ?? [] ).map( ( step ) => step.status ).join() ] ),
            state.projects.map( ( project ) => [ project.id, project.name, project.waiting?.id ?? null, project.within ?? null ] ),
            Object.keys( state.appFailures ?? {} ).sort(), state.conversationId, chatShown( state ), state.place, state.projectId,
            Array.from( sessionsOpen ), heldClosed.has( shownRoot?.key ), state.session?.busy === true,
            Array.from( plansOpen ), mainView, chatsClosed.has( shown?.key ), projectsClosed.has( shown?.key ),
            Array.from( opened.get( shown?.key ) ?? [] ), activeChatId( state ), state.programs, programsClosed.has( shown?.key ), state.gitStatus ] );

        if ( key === lastKey && state.tree === lastTree )
            return;

        lastKey = key;
        lastTree = state.tree;
        root.classList.toggle( 'folded', folded );
        rail.title = 'Project Explorer (' + actions.shortcutLabel( 'Shift+E' ) + ')';
        empty.hidden = shown !== null;
        tree.hidden = shown === null;

        const done = state.tree !== null && shown !== null && state.tree.key === shown.key ? state.tree.done : null;

        note.hidden = done === null || done.problem === null;
        note.textContent = done?.problem ?? '';

        // Folded or slid away, nothing is drawn or read; it is read again when it shows.
        if ( shown === null || !showing )
        {
            clear( tree );

            return;
        }

        const hadFocus = tree.contains( document.activeElement );
        const focusedPath = hadFocus ? document.activeElement.closest( '.explorer-row' )?.dataset.path ?? null : null;
        const typing = tree.querySelector( 'input' );
        const rows = [];

        // What the person has typed so far survives the redraw.
        if ( typing !== null && editing !== null )
            editing.value = typing.value;

        const folders = openFolders( shown.key );

        rows.push( projectRow( shown, state ) );

        if ( !projectsClosed.has( shown.key ) )
        {
            heldProjectRows( shown, state, rows );
            rows.push( folderRow( shown, state, folders ) );

            if ( folders.has( '' ) )
                rowsOf( shown, state, milaFilesInRoot( state, shown ), folders, '', 2, rows );

            chatRows( shown, state, rows );
            programRows( shown, state, rows );
        }
        drawing = true;
        tree.replaceChildren( ...rows );
        drawing = false;

        const input = tree.querySelector( 'input' );

        if ( input !== null )
        {
            input.focus();

            // A file's name is chosen up to its extension, as a file manager chooses it, once, when the field opens.
            if ( editing.fresh )
            {
                const dot = input.value.lastIndexOf( '.' );

                editing.fresh = false;
                input.setSelectionRange( 0, dot > 0 ? dot : input.value.length );
            }
        }
        else if ( focusedPath !== null )
        {
            tree.querySelector( '.explorer-row[data-path="' + CSS.escape( focusedPath ) + '"]' )?.focus();
        }

        if ( reveal )
            pendingReveal = true;

        // Scrolled to once it is drawn: a file's row may wait for its folder to be read.
        if ( pendingReveal )
        {
            const current = tree.querySelector( '.explorer-row[aria-current="page"]' );

            if ( current !== null )
            {
                pendingReveal = false;
                current.scrollIntoView( { block: 'nearest' } );
            }
        }
    }

    /**
     * Opens the folders down to the file the main view shows, when it is one of the project's; whether there is one to
     * show.
     */
    function openToShownFile( shown, state )
    {
        const request = state.creation?.request ?? null;

        if ( request === null )
            return state.place === 'chat' || state.place === 'project';

        const path = request.type === 'project.file_open' ? request.path : pathInRoot( shown.path, request.path );

        if ( typeof path !== 'string' || path.length === 0 )
            return false;

        const folders = openFolders( shown.key );
        const parts = path.split( '/' );

        projectsClosed.delete( shown.key );
        folders.add( '' );

        for ( let depth = 1; depth < parts.length; depth = depth + 1 )
            folders.add( parts.slice( 0, depth ).join( '/' ) );

        return true;
    }

    return { render };
}
