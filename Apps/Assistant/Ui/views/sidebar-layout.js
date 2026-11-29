// The sidebar's width, fold and hidden lists (AssistantInterface.md 4.1 and 4.10): the person's, kept in the window's
// own storage, which may refuse or be empty, so every read falls back to the defaults.

export const sidebarDefaultWidth = 256;
export const sidebarNarrowest = 200;
export const sidebarWidest = 400;

const widthKey = 'mila.sidebar.width';
const foldedKey = 'mila.sidebar.folded';
const hiddenKeys = { projects: 'mila.sidebar.hidden.projects', chats: 'mila.sidebar.hidden.chats' };

function shownEverything()
{
    return { projects: false, chats: false };
}

/** A dragged or stored width, whole pixels within the sidebar's bounds. */
export function clampSidebarWidth( width )
{
    if ( !Number.isFinite( width ) )
        return sidebarDefaultWidth;

    return Math.round( Math.min( sidebarWidest, Math.max( sidebarNarrowest, width ) ) );
}

export function readSidebarLayout( storage )
{
    try
    {
        const width = storage.getItem( widthKey );

        return {
            width: width === null ? sidebarDefaultWidth : clampSidebarWidth( Number( width ) ),
            folded: storage.getItem( foldedKey ) === 'true',
            hidden: {
                projects: storage.getItem( hiddenKeys.projects ) === 'true',
                chats: storage.getItem( hiddenKeys.chats ) === 'true'
            }
        };
    } catch {
        return { width: sidebarDefaultWidth, folded: false, hidden: shownEverything() };
    }
}

export function keepSidebarLayout( storage, layout )
{
    try
    {
        storage.setItem( widthKey, String( layout.width ) );
        storage.setItem( foldedKey, layout.folded ? 'true' : 'false' );
        storage.setItem( hiddenKeys.projects, layout.hidden.projects ? 'true' : 'false' );
        storage.setItem( hiddenKeys.chats, layout.hidden.chats ? 'true' : 'false' );
    } catch {
        // Not kept: the window opens on the defaults next time.
    }
}
