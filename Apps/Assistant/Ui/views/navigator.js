// The Navigator (Todd's walk 22, 2026-11-30): a strip of icons at the window's edge, each named by its tooltip. The
// Workspace is always first and Chats second, for the chats in no project; a project joins it when it is opened in this run, from the workspace, a recent list or
// Mila, and stays until the person closes it here or the window closes (Todd's walk 28: a project kept from the last
// run showed "but no project has actually be chosen"). The project the person is in is marked, and its explorer is the
// panel beside the strip; activating that project's icon again folds the panel away.

import { element, button, setIcon, clear } from '../dom.js';
import { projectHere } from '../state.js';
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
            actions.openPlace( 'workspace' );

        if ( target.dataset.action === 'navigator-chats' )
            actions.openPlace( 'chats' );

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
        openViewMenu( root, target, [ { label: 'Close project', choose: () => close( target.dataset.project ) } ],
            { x: event.clientX, y: event.clientY } );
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

        // A project deleted elsewhere leaves the strip.
        const shown = opened.map( ( id ) => state.projects.find( ( project ) => project.id === id ) ).filter( ( project ) => project !== undefined );
        // A chat in no project, and the list of all chats, are marked by Chats; the Workspace only by itself and the
        // places it gathers (Todd's walk, 2026-11-30: "The workspace icon shows selected for the initial Greetings chat").
        const inChats = here === null && ( state.place === 'chat' || state.place === 'chats' );
        const key = JSON.stringify( [ here, inChats, shown.map( ( project ) => [ project.id, project.name ] ) ] );

        if ( key === lastKeyShown )
            return;

        lastKeyShown = key;
        clear( strip );
        strip.append( icon( 'navigator-workspace', 'workspace', 'Workspace', here === null && !inChats ),
            icon( 'navigator-chats', 'chats', 'Chats', inChats ) );

        if ( shown.length > 0 )
            strip.append( element( 'div', 'navigator-rule' ) );

        for ( const project of shown )
        {
            const item = icon( 'navigator-project', 'folder', project.name, project.id === here );

            item.dataset.project = project.id;
            strip.append( item );
        }
    }

    return { render };
}
