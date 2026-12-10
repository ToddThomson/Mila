// A reload of the page returns the person to the place they were on (Todd's review, 2026-12-10: each change to the page
// reloaded the window onto the Workspace, away from the project being reviewed). Kept in the window's session storage,
// which outlives a reload and not a new window, so a window started afresh opens as it always has.

const placeKey = 'mila.reload.place';

/** What to keep of where the person is: the place, and the project, project previewed or chat it names. */
export function placeToKeep( state )
{
    if ( state.place === 'project' )
        return { place: 'project', id: state.projectId ?? null };

    if ( state.place === 'preview' )
        return { place: 'preview', id: state.previewId ?? null };

    if ( state.place === 'chat' )
        return { place: 'chat', id: state.opening ?? state.conversationId ?? null };

    return { place: state.place, id: null };
}

/**
 * Where to go back to, once the projects and chats are listed: `{place, id}`, or null to stay where the window opened,
 * when nothing was kept or what was kept is no longer stored.
 */
export function placeToRestore( kept, state )
{
    if ( kept === null || typeof kept !== 'object' || typeof kept.place !== 'string' )
        return null;

    const stored = ( list ) => typeof kept.id === 'string' && list.some( ( item ) => item.id === kept.id );

    if ( kept.place === 'project' || kept.place === 'preview' )
        return stored( state.projects ) ? { place: kept.place, id: kept.id } : null;

    if ( kept.place === 'chat' )
        return stored( state.conversations ) ? { place: 'chat', id: kept.id } : null;

    return [ 'projects', 'chats', 'activity', 'reach' ].includes( kept.place ) ? { place: kept.place, id: null } : null;
}

export function keepPlace( storage, state )
{
    try
    {
        storage?.setItem( placeKey, JSON.stringify( placeToKeep( state ) ) );
    } catch {
        // Not kept: the reload opens where a new window does.
    }
}

/** What was kept before the reload, taken once: a later reload keeps afresh. */
export function takeKeptPlace( storage )
{
    try
    {
        const kept = storage?.getItem( placeKey ) ?? null;

        storage?.removeItem( placeKey );

        return kept === null ? null : JSON.parse( kept );
    } catch {
        return null;
    }
}
