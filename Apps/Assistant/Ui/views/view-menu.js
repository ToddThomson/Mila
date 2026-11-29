// A view's own menu (AssistantProjects.md 4.1 and 5): opened from a button in the view's head or on a row, its items
// drawn when it opens, closed by a choice, Esc, or a click outside it.

import { element, button, setIcon } from '../dom.js';

let openMenu = null;

function closeOpen()
{
    if ( openMenu === null )
        return;

    const closing = openMenu;

    openMenu = null;
    closing.menu.remove();
    closing.opener?.setAttribute( 'aria-expanded', 'false' );
}

let listening = false;

/** A click outside the open menu closes it, and Esc closes it before anything else hears the key. */
function listen()
{
    if ( listening )
        return;

    listening = true;

    document.addEventListener( 'click', ( event ) =>
    {
        if ( openMenu !== null && !openMenu.menu.contains( event.target ) && !openMenu.opener?.contains( event.target ) )
            closeOpen();
    } );

    document.addEventListener( 'keydown', ( event ) =>
    {
        if ( event.key === 'Escape' && openMenu !== null )
        {
            const opener = openMenu.opener;

            event.stopPropagation();
            closeOpen();
            opener?.focus();
        }
    }, true );
}

/**
 * Opens a menu of @p items beside @p opener, inside @p holder, which is positioned. Each item is `{ label, choose,
 * checked?, danger? }`, or `null` for a separator. Opening it again from the same opener closes it.
 */
export function openViewMenu( holder, opener, items, at = null )
{
    listen();

    const again = openMenu !== null && openMenu.opener === opener && at === null;

    closeOpen();

    if ( again )
        return;

    const menu = element( 'div', 'menu view-menu' );

    menu.setAttribute( 'role', 'menu' );

    for ( const item of items )
    {
        if ( item === null )
        {
            menu.append( element( 'div', 'menu-separator' ) );
            continue;
        }

        const entry = button( 'menu-item' + ( item.danger ? ' danger' : '' ), null );
        const mark = element( 'span', 'menu-check' );

        entry.setAttribute( 'role', item.checked === undefined ? 'menuitem' : 'menuitemcheckbox' );

        if ( item.checked !== undefined )
        {
            entry.setAttribute( 'aria-checked', item.checked ? 'true' : 'false' );

            if ( item.checked )
                setIcon( mark, 'check' );

            entry.append( mark );
        }

        entry.append( element( 'span', 'menu-item-name', item.label ) );
        entry.addEventListener( 'click', ( event ) =>
        {
            event.stopPropagation();
            closeOpen();
            item.choose();
        } );
        menu.append( entry );
    }

    const box = holder.getBoundingClientRect();

    if ( at !== null )
    {
        menu.style.left = Math.max( 4, at.x - box.left ) + 'px';
        menu.style.top = ( at.y - box.top + holder.scrollTop ) + 'px';
    }
    else
    {
        const place = opener.getBoundingClientRect();

        menu.style.top = ( place.bottom - box.top + holder.scrollTop + 4 ) + 'px';
        menu.style.right = Math.max( 4, box.right - place.right ) + 'px';
    }

    holder.append( menu );
    opener?.setAttribute( 'aria-expanded', 'true' );
    openMenu = { menu, opener };
    menu.querySelector( '.menu-item' )?.focus();
}

/** Whether a view's menu is open, which Esc closes before anything else. */
export function viewMenuOpen()
{
    return openMenu !== null;
}
