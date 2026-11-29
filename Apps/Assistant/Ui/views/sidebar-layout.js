// The sidebar's hidden lists (AssistantInterface.md 4.1): the person's, kept in the window's own storage, which may
// refuse or be empty, so every read falls back to everything shown. Its width and fold are its site's
// (dock-layout.js, AssistantProjects.md 5).

const hiddenKeys = { projects: 'mila.sidebar.hidden.projects', chats: 'mila.sidebar.hidden.chats' };

function shownEverything()
{
    return { projects: false, chats: false };
}

export function readSidebarHidden( storage )
{
    try
    {
        return {
            projects: storage.getItem( hiddenKeys.projects ) === 'true',
            chats: storage.getItem( hiddenKeys.chats ) === 'true'
        };
    } catch {
        return shownEverything();
    }
}

export function keepSidebarHidden( storage, hidden )
{
    try
    {
        storage.setItem( hiddenKeys.projects, hidden.projects ? 'true' : 'false' );
        storage.setItem( hiddenKeys.chats, hidden.chats ? 'true' : 'false' );
    } catch {
        // Not kept: the window opens with every list shown next time.
    }
}
