// The Navigator (Todd's walk 22, 2026-11-30): a strip of icons at the window's edge, each named by its tooltip, in the
// order Workspace, Project, Chat (Todd, 2026-12-01). The Workspace is always there. A project joins the strip when it is
// opened in this run, from the workspace, a recent list or Mila, and stays until the person closes it here or the window
// closes (Todd's walk 28: a project kept from the last run showed "but no project has actually be chosen"). The Chat is
// the person's one conversation, there once they have written (AssistantMasterSession.md 4.1). What the person is in is
// marked, and the panel beside the strip is the project's explorer, or the Workspace Explorer outside any project
// (AssistantWorkspaceNodes.md 5.1); activating the icon of the place shown again folds it away.

import { element, button, setIcon, clear } from '../dom.js';
import { projectHere, activeChatId, conversationShowsExchange } from '../state.js';
import { openViewMenu } from './view-menu.js';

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

/** The strip with @p here added at its end when it is not on it yet. */
export function withProject( opened, here )
{
    return here === null || opened.includes( here ) ? opened : [ ...opened, here ];
}

/** The chat in no project the person is in, by its id, or null in a project's chat, a new chat or anywhere else. */
export function chatHere( state )
{
    return state.place === 'chat' && projectHere( state ) === null ? state.opening ?? state.conversationId ?? null : null;
}

/**
 * The strip's icons in order, each `{kind, id, label, current}`: the Workspace, the projects @p opened that still exist,
 * and the current chat once there is one, marked while it is shown; an earlier chat being read marks nothing.
 */
export function navigatorItems( state, opened )
{
    const here = projectHere( state );
    const loose = chatHere( state );
    const items = [ { kind: 'workspace', id: null, label: 'Workspace', current: here === null && loose === null } ];

    for ( const id of opened )
    {
        const project = state.projects.find( ( candidate ) => candidate.id === id );

        if ( project !== undefined )
            items.push( { kind: 'project', id, label: project.name, current: id === here } );
    }

    const chat = activeChatId( state );

    if ( chat !== null )
    {
        const item = state.conversations.find( ( candidate ) => candidate.id === chat );
        // Shown with the pane to itself, or risen over the place (AssistantMasterSession.md 7).
        const shown = ( state.place === 'chat' && ( state.opening ?? state.conversationId ) === chat )
            || ( conversationShowsExchange( state ) && state.conversationId === chat );

        items.push( { kind: 'chat', id: chat, label: item !== undefined && item.named !== false ? item.title : 'New chat', current: shown } );
    }

    return items;
}

export function createNavigatorView( root, storage, actions )
{
    const strip = element( 'div', 'navigator-strip' );
    let opened = [];
    let lastHere = null;
    let lastKeyShown = '';

    root.append( strip );

    function close( id )
    {
        opened = opened.filter( ( each ) => each !== id );
        lastKeyShown = '';

        if ( projectHere( actions.getState() ) === id )
            actions.openPlace( 'workspace' );
        else
            actions.rerender();
    }

    root.addEventListener( 'click', ( event ) =>
    {
        const target = event.target.closest( '[data-action]' );

        if ( target === null || !root.contains( target ) )
            return;

        if ( target.dataset.action === 'navigator-workspace' )
            actions.openWorkspacePanel();

        // The chat risen over the place folds back on its icon, as a project's folds its explorer.
        if ( target.dataset.action === 'navigator-chat' && conversationShowsExchange( actions.getState() ) )
            actions.dispatch( { type: 'conversation.fold' } );
        else if ( target.dataset.action === 'navigator-chat' )
            actions.openConversation( target.dataset.chat );

        if ( target.dataset.action === 'navigator-project' )
        {
            const id = target.dataset.project;

            if ( projectHere( actions.getState() ) === id )
                actions.foldView( 'explorer' );
            else
                actions.openProjectPanel( id );
        }
    } );

    root.addEventListener( 'contextmenu', ( event ) =>
    {
        const target = event.target.closest( '[data-action="navigator-project"]' );

        if ( target === null )
            return;

        event.preventDefault();

        const item = { label: 'Close project', choose: () => close( target.dataset.project ) };

        openViewMenu( root, target, [ item ], { x: event.clientX, y: event.clientY } );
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

        // A project opened from anywhere joins the strip, and the last one the person was in is kept for the next start.
        if ( here !== null && here !== lastHere )
        {
            opened = withProject( opened, here );
            keep( storage, lastKey, here );
        }

        lastHere = here;

        const items = navigatorItems( state, opened );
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

            const made = item.kind === 'project' ? icon( 'navigator-project', 'projects', item.label, item.current )
                : icon( 'navigator-chat', 'chats', item.label, item.current );

            if ( item.kind === 'project' )
                made.dataset.project = item.id;
            else
                made.dataset.chat = item.id;

            strip.append( made );
        }
    }

    return { render };
}
