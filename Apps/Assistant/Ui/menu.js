// Mila Assistant's menu (AssistantMenu.md): File, Edit, View and Help, defined once from what the window shows. Each
// item does what a button, a key or a view's own menu already does, so the menu is a way to find a command, never a
// command of its own. A label's `&` marks its access key, as Windows writes them, except in a `literal` one, a name as
// the person wrote it.

/**
 * The menus for @p shown: `setup` while the first-run setup shows, when only File's Exit and Edit are offered, as a
 * setup assistant's menus are (AssistantOnboarding.md 4.1); `sidebar` and `files` whether each view shows, and
 * `filesHere` whether there is a project whose files the explorer can show.
 */
export function menuDefinition( shown )
{
    const edit = [
        item( 'undo', '&Undo', 'Ctrl+Z' ),
        item( 'redo', '&Redo', 'Ctrl+Y' ),
        separator(),
        item( 'cut', 'Cu&t', 'Ctrl+X' ),
        item( 'copy', '&Copy', 'Ctrl+C' ),
        item( 'paste', '&Paste', 'Ctrl+V' ),
        item( 'select-all', 'Select &All', 'Ctrl+A' )
    ];

    // No menu while the setup shows: it is one sheet with one way forward (Todd's walk, 2026-11-30: "The top menu should
    // not render during the onboarding"); the window's own buttons close it.
    if ( shown.setup )
        return [];

    return [
        menu( 'file', '&File', [
            item( 'new-chat', '&New Chat', 'Ctrl+N' ),
            item( 'new-project', 'New &Project...' ),
            ...recentItems( shown.recent ),
            separator(),
            item( 'settings', '&Settings...', 'Ctrl+,' ),
            separator(),
            item( 'exit', 'E&xit', 'Alt+F4' )
        ] ),
        menu( 'edit', '&Edit', [ ...edit, separator(), item( 'search', '&Search...', 'Ctrl+K' ) ] ),
        menu( 'view', '&View', [
            { ...check( 'files', '&Project', 'Ctrl+Shift+E', shown.files ), enabled: shown.filesHere },
            separator(),
            item( 'zoom-in', 'Zoom &In', 'Ctrl+=' ),
            item( 'zoom-out', 'Zoom &Out', 'Ctrl+-' ),
            item( 'zoom-reset', '&Actual Size', 'Ctrl+0' ),
            separator(),
            item( 'full-screen', 'F&ull Screen', 'F11' )
        ] ),
        menu( 'help', '&Help', [
            item( 'about', '&About Mila Assistant' ),
            item( 'license', 'Mila\'s &License' )
        ] )
    ];
}

/**
 * The recent projects, then the recent chats, each group under its own heading and each name as it is written (Todd's
 * walk 22, 2026-11-30: "Recents go into the File->Open Recent"; 2026-12-01: "Chats and projects need to be separated.
 * The numbers from Files is poor"); nothing while there are none.
 */
function recentItems( recent )
{
    if ( recent === undefined )
        return [];

    const items = [];

    for ( const [ kind, title, list ] of [ [ 'project', 'Projects', recent.projects ], [ 'chat', 'Chats', recent.chats ] ] )
    {
        if ( list.length === 0 )
            continue;

        items.push( separator(), heading( title ) );
        items.push( ...list.map( ( entry ) => ( { ...item( 'recent-' + kind + ':' + entry.id, entry.name ), literal: true } ) ) );
    }

    return items;
}

/** Whether a menu's entry is one a person can move to and choose: not a separator, nor a group's heading. */
export function isChoosable( entry )
{
    return entry.separator !== true && entry.heading === undefined;
}

/** A label without its `&`, and the letter after it, lower case, or null. */
export function accessKey( label )
{
    const at = label.indexOf( '&' );

    if ( at < 0 || at + 1 >= label.length )
        return { text: label.replace( '&', '' ), key: null, at: -1 };

    return { text: label.slice( 0, at ) + label.slice( at + 1 ), key: label[ at + 1 ].toLowerCase(), at };
}

function menu( id, label, items )
{
    return { id, label, items };
}

function item( id, label, key )
{
    return { id, label, key: key ?? null, enabled: true, checked: null };
}

function check( id, label, key, checked )
{
    return { ...item( id, label, key ), checked: checked === true };
}

function separator()
{
    return { separator: true };
}

/** A group's name over its items, which is read but never moved to or chosen. */
function heading( text )
{
    return { heading: text };
}
