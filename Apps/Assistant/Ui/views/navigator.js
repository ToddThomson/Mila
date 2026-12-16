// The Navigator (Todd's walk 22, 2026-11-30): a strip of icons at the window's edge, each named by its tooltip, in the
// order Workspace, then the project in focus (Todd, 2026-12-01). The Workspace is always there; a project is there only
// while it is in focus, as a project is in focus or not and is never opened or closed (Todd, 2026-12-15: "Only the
// current project in focus needs to be shown"). The conversation is no place of its own: it rises over the place in focus, so the strip has no Chat (Todd,
// 2026-12-15: both a chat and the project were marked). What is in focus is marked, and the panel beside the strip is
// the project's explorer, or the Workspace Explorer outside any project (AssistantWorkspaceNodes.md 5.1); activating the
// icon of the place shown again folds it away.

import { element, button, setIcon, clear } from '../dom.js';
import { projectHere, activeChatId } from '../state.js';

const lastKey = 'mila.navigator.last';

function keep( storage, key, value )
{
    try
    {
        storage?.setItem( key, value );
    } catch {
        // Not kept: the window opens on the Workspace next time.
    }
}

/** The project the person was last in, for a window that opens on it. */
export function readLastProject( storage )
{
    try
    {
        return storage.getItem( lastKey );
    } catch {
        return null;
    }
}

/**
 * The strip's icons in order, each `{kind, id, label, current, active}`: the Workspace, then the project in focus, if
 * there is one, which is marked; then the project Mila's active chat is in, when it is another, so it stays one click
 * from its explorer after the person leaves it (Todd, 2026-12-16). Its icon is drawn as any other: the strip's icons are
 * never coloured, the one shown having the line beside it (Todd, the same day). A chat, read or risen, is in the
 * Workspace or the project it is over.
 */
export function navigatorItems( state )
{
    const here = projectHere( state );
    const project = here === null ? undefined : state.projects.find( ( candidate ) => candidate.id === here );
    const chatId = activeChatId( state );
    const activeId = chatId === null ? null : state.conversations.find( ( item ) => item.id === chatId )?.project ?? null;
    const active = activeId === null ? undefined : state.projects.find( ( candidate ) => candidate.id === activeId );
    const items = [ { kind: 'workspace', id: null, label: 'Workspace', current: project === undefined, active: false } ];

    if ( project !== undefined )
        items.push( { kind: 'project', id: here, label: project.name, current: true, active: here === activeId } );

    if ( active !== undefined && activeId !== here )
        items.push( { kind: 'project', id: activeId, label: active.name, current: false, active: true } );

    return items;
}

export function createNavigatorView( root, storage, actions )
{
    const strip = element( 'div', 'navigator-strip' );
    let lastHere = null;
    let lastKeyShown = '';

    root.append( strip );

    root.addEventListener( 'click', ( event ) =>
    {
        const target = event.target.closest( '[data-action]' );

        if ( target === null || !root.contains( target ) )
            return;

        if ( target.dataset.action === 'navigator-workspace' )
            actions.openWorkspacePanel();

        if ( target.dataset.action === 'navigator-project' )
        {
            const id = target.dataset.project;

            if ( projectHere( actions.getState() ) === id )
                actions.foldView( 'explorer' );
            else
                actions.focusProjectWithExplorer( id );
        }
    } );

    function icon( action, name, label, current )
    {
        const made = button( 'navigator-item', null, action );

        setIcon( made, name );
        made.title = label;
        made.setAttribute( 'aria-label', label );

        if ( current )
            made.setAttribute( 'aria-current', 'page' );

        return made;
    }

    function render( state )
    {
        const here = projectHere( state );

        // The project last in focus is kept for the next start.
        if ( here !== null && here !== lastHere )
            keep( storage, lastKey, here );

        lastHere = here;

        const items = navigatorItems( state );
        const key = JSON.stringify( items );

        if ( key === lastKeyShown )
            return;

        lastKeyShown = key;
        clear( strip );

        for ( const item of items )
        {
            if ( item.kind === 'workspace' )
            {
                strip.append( icon( 'navigator-workspace', 'workspace', item.label, item.current ) );

                if ( items.length > 1 )
                    strip.append( element( 'div', 'navigator-rule' ) );

                continue;
            }

            const made = icon( 'navigator-project', 'projects', item.label, item.current );

            made.dataset.project = item.id;

            strip.append( made );
        }
    }

    return { render };
}
