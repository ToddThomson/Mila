// The menu bar in the window's title bar on Windows (AssistantMenu.md 1 and 4): Mila's mark, the menus of menu.js and
// the window's name, the rest of the row the window's drag area, its buttons the system's. It behaves as Windows' own
// menus do: Alt or F10 moves to it, Alt with a letter opens a menu, arrows, Home and End move, Enter or Space choose,
// a letter chooses the item it marks, Escape steps back out. A click on it never takes focus from what the person was
// typing in, so Edit acts on that.

import { element, milaMark, clear } from '../dom.js';
import { accessKey, isChoosable } from '../menu.js';

export function createMenuBarView( root, actions )
{
    const bar = element( 'div', 'menu-bar' );
    const name = element( 'span', 'title-bar-name', 'Mila Assistant' );

    bar.setAttribute( 'role', 'menubar' );
    bar.setAttribute( 'aria-label', 'Menu' );
    root.append( milaMark( 'title-bar-mark' ), bar, name );

    let menus = [];
    let lastKey = '';
    let heads = [];
    let open = -1;
    let active = -1;
    let popup = null;
    let entered = false;
    let returnTo = null;

    // Alt pressed alone moves to the bar when it is let go; any other key with it is a chord, not that.
    let altAlone = false;

    function render( definition )
    {
        const key = JSON.stringify( definition );

        if ( key === lastKey )
            return;

        const focused = focusedHead();

        lastKey = key;
        menus = definition;
        clear( bar );

        heads = menus.map( ( each, index ) =>
        {
            const head = element( 'button', 'title-menu-head' );

            head.type = 'button';
            head.tabIndex = -1;
            head.setAttribute( 'role', 'menuitem' );
            head.setAttribute( 'aria-haspopup', 'menu' );
            head.setAttribute( 'aria-expanded', 'false' );
            head.append( ...labelled( each.label ) );
            head.addEventListener( 'pointerdown', ( event ) => onHeadDown( event, index ) );
            head.addEventListener( 'pointerenter', () => onHeadEnter( index ) );
            bar.append( head );

            return head;
        } );

        // A menu open while what it lists changes is drawn again, at the same item where it still has one; with no menus
        // left, as while the setup shows, the bar is left.
        if ( menus.length === 0 && ( open >= 0 || entered ) )
            leave();
        else if ( open >= 0 )
            showMenu( Math.min( open, menus.length - 1 ), active );
        else if ( focused >= 0 )
            focusHead( Math.min( focused, heads.length - 1 ) );
    }

    /** A key the bar or its menu acted on goes no further, so Escape here never also stops a reply. */
    function handled( event )
    {
        event.preventDefault();
        event.stopPropagation();
    }

    function restoreFocus()
    {
        const back = returnTo;

        returnTo = null;

        if ( back !== null && back.isConnected && typeof back.focus === 'function' )
            back.focus();
        else if ( root.contains( document.activeElement ) )
            document.activeElement.blur();
    }

    /**
     * A label's words with its access key underlined, which shows while Alt is held or the bar is used by keys; a literal
     * one, a name as the person wrote it, has none.
     */
    function labelled( label, literal )
    {
        if ( literal === true )
            return [ document.createTextNode( label ) ];

        const { text, at } = accessKey( label );

        if ( at < 0 )
            return [ document.createTextNode( text ) ];

        const marked = element( 'span', 'access-key', text[ at ] );

        return [ document.createTextNode( text.slice( 0, at ) ), marked, document.createTextNode( text.slice( at + 1 ) ) ];
    }

    /** Into the bar from the keyboard, at its first menu or @p index, remembering where to go back to. */
    function enter( index )
    {
        if ( returnTo === null && !root.contains( document.activeElement ) )
            returnTo = document.activeElement;

        entered = true;
        root.classList.add( 'keyed' );
        focusHead( index );
    }

    function focusHead( index )
    {
        heads.forEach( ( head, at ) => { head.tabIndex = at === index ? 0 : -1; } );
        heads[ index ]?.focus();
    }

    /** Out of the bar, back where the person was. */
    function leave()
    {
        closeMenu();
        entered = false;
        root.classList.remove( 'keyed' );
        heads.forEach( ( head ) => { head.tabIndex = -1; } );
        restoreFocus();
    }

    function showMenu( index, at )
    {
        // Opened by a click too, focus goes back to the field the person was in when it closes.
        if ( returnTo === null && !root.contains( document.activeElement ) )
            returnTo = document.activeElement;

        closeMenu();

        const shown = menus[ index ];

        if ( shown === undefined )
            return;

        open = index;
        popup = element( 'div', 'title-menu-popup' );
        popup.setAttribute( 'role', 'menu' );
        popup.setAttribute( 'aria-label', accessKey( shown.label ).text );

        shown.items.forEach( ( entry, position ) =>
        {
            if ( entry.separator )
            {
                const line = element( 'div', 'title-menu-separator' );

                line.setAttribute( 'role', 'separator' );
                popup.append( line );

                return;
            }

            if ( entry.heading !== undefined )
            {
                const title = element( 'div', 'title-menu-heading', entry.heading );

                title.setAttribute( 'role', 'presentation' );
                popup.append( title );

                return;
            }

            const row = element( 'div', 'title-menu-item' );
            const words = element( 'span', 'title-menu-label' );
            const keys = element( 'span', 'title-menu-key', entry.key ?? '' );
            const mark = element( 'span', 'title-menu-check' );

            row.dataset.position = String( position );
            row.tabIndex = -1;
            row.setAttribute( 'role', entry.checked === null ? 'menuitem' : 'menuitemcheckbox' );

            if ( entry.checked !== null )
            {
                row.setAttribute( 'aria-checked', String( entry.checked ) );
                mark.textContent = entry.checked ? '✓' : '';
            }

            if ( !entry.enabled )
                row.setAttribute( 'aria-disabled', 'true' );

            words.append( ...labelled( entry.label, entry.literal ) );
            row.append( mark, words, keys );
            row.addEventListener( 'pointerdown', ( event ) => event.preventDefault() );
            row.addEventListener( 'pointerenter', () => moveTo( position, false ) );
            row.addEventListener( 'click', () => choose( position ) );
            popup.append( row );
        } );

        const head = heads[ index ];

        popup.style.left = head.offsetLeft + 'px';
        root.append( popup );
        head.setAttribute( 'aria-expanded', 'true' );
        head.classList.add( 'open' );
        active = -1;

        if ( at !== undefined && at >= 0 )
            moveTo( at, true );
        else if ( entered )
            moveTo( step( -1, 1 ), true );
    }

    function closeMenu()
    {
        if ( popup !== null )
            popup.remove();

        if ( open >= 0 && heads[ open ] !== undefined )
        {
            heads[ open ].setAttribute( 'aria-expanded', 'false' );
            heads[ open ].classList.remove( 'open' );
        }

        popup = null;
        open = -1;
        active = -1;
    }

    /** The next item from @p from in @p direction that is neither a separator nor a heading, wrapping round. */
    function step( from, direction )
    {
        const items = menus[ open ]?.items ?? [];

        for ( let moved = 1; moved <= items.length; moved = moved + 1 )
        {
            const at = ( ( from + direction * moved ) % items.length + items.length ) % items.length;

            if ( isChoosable( items[ at ] ) )
                return at;
        }

        return -1;
    }

    function rowAt( position )
    {
        return popup?.querySelector( '[data-position="' + position + '"]' ) ?? null;
    }

    function moveTo( position, focus )
    {
        rowAt( active )?.classList.remove( 'active' );
        active = position;

        const row = rowAt( position );

        if ( row === null )
            return;

        row.classList.add( 'active' );

        if ( focus )
            row.focus();
    }

    /** An item chosen: the menu closes, focus goes back to where the person was, then the item does its work. */
    function choose( position )
    {
        const entry = menus[ open ]?.items[ position ];

        if ( entry === undefined || !isChoosable( entry ) || !entry.enabled )
            return;

        leave();
        actions.menuChosen( entry.id );
    }

    // A pointer on a menu's head opens or closes it without taking focus from what the person was typing in.
    function onHeadDown( event, index )
    {
        if ( event.button !== 0 )
            return;

        event.preventDefault();

        if ( open === index )
        {
            if ( entered )
                closeMenu();
            else
                leave();

            return;
        }

        showMenu( index );
    }

    // With a menu open, the pointer moving to another head opens that one, as Windows' menus do.
    function onHeadEnter( index )
    {
        if ( open >= 0 && open !== index )
            showMenu( index );
    }

    /** The menu whose access key is @p letter, or the item in the open one, or -1. */
    function headFor( letter )
    {
        return menus.findIndex( ( each ) => accessKey( each.label ).key === letter );
    }

    function itemFor( letter )
    {
        return ( menus[ open ]?.items ?? [] ).findIndex( ( entry ) => isChoosable( entry ) && entry.literal !== true
            && accessKey( entry.label ).key === letter );
    }

    function focusedHead()
    {
        return heads.indexOf( document.activeElement );
    }

    function onKeyDown( event )
    {
        if ( event.key === 'Alt' )
        {
            altAlone = !event.repeat;
            root.classList.add( 'keyed' );

            return;
        }

        altAlone = false;

        if ( menus.length === 0 )
            return;

        // Alt with a menu's letter opens it, wherever the person is.
        if ( event.altKey && !event.ctrlKey && !event.metaKey && event.key.length === 1 )
        {
            const index = headFor( event.key.toLowerCase() );

            if ( index >= 0 )
            {
                handled( event );
                enter( index );
                showMenu( index );
            }

            return;
        }

        if ( event.key === 'F10' && !event.altKey && !event.ctrlKey && !event.shiftKey && !event.metaKey )
        {
            handled( event );

            if ( entered )
                leave();
            else
                enter( 0 );

            return;
        }

        if ( !entered && open < 0 )
            return;

        if ( open >= 0 )
            onMenuKey( event );
        else
            onBarKey( event );
    }

    function onBarKey( event )
    {
        const at = Math.max( 0, focusedHead() );

        if ( event.key === 'ArrowRight' || event.key === 'ArrowLeft' )
        {
            handled( event );
            focusHead( ( at + ( event.key === 'ArrowRight' ? 1 : -1 ) + heads.length ) % heads.length );

            return;
        }

        if ( event.key === 'ArrowDown' || event.key === 'Enter' || event.key === ' ' )
        {
            handled( event );
            showMenu( at );

            return;
        }

        if ( event.key === 'Escape' || event.key === 'Tab' )
        {
            handled( event );
            leave();

            return;
        }

        if ( event.key.length === 1 && !event.ctrlKey && !event.metaKey )
        {
            const index = headFor( event.key.toLowerCase() );

            handled( event );

            if ( index >= 0 )
            {
                focusHead( index );
                showMenu( index );
            }
        }
    }

    function onMenuKey( event )
    {
        const items = menus[ open ].items;

        if ( event.key === 'ArrowDown' || event.key === 'ArrowUp' )
        {
            handled( event );
            moveTo( step( active < 0 && event.key === 'ArrowUp' ? 0 : active, event.key === 'ArrowDown' ? 1 : -1 ), true );

            return;
        }

        if ( event.key === 'Home' || event.key === 'End' )
        {
            handled( event );
            moveTo( event.key === 'Home' ? step( -1, 1 ) : step( items.length, -1 ), true );

            return;
        }

        if ( event.key === 'ArrowRight' || event.key === 'ArrowLeft' )
        {
            handled( event );

            const next = ( open + ( event.key === 'ArrowRight' ? 1 : -1 ) + heads.length ) % heads.length;

            if ( !entered )
                enter( next );
            else
                focusHead( next );

            showMenu( next );

            return;
        }

        if ( event.key === 'Enter' || event.key === ' ' )
        {
            handled( event );

            if ( active >= 0 )
                choose( active );

            return;
        }

        if ( event.key === 'Escape' )
        {
            handled( event );

            const index = open;

            // Opened from the keyboard, Escape steps back to the bar; opened by a click, it leaves.
            if ( entered )
            {
                closeMenu();
                focusHead( index );
            } else {
                leave();
            }

            return;
        }

        if ( event.key === 'Tab' )
        {
            handled( event );
            leave();

            return;
        }

        if ( event.key.length === 1 && !event.ctrlKey && !event.metaKey && !event.altKey )
        {
            handled( event );

            const position = itemFor( event.key.toLowerCase() );

            if ( position >= 0 )
                choose( position );
        }
    }

    function onKeyUp( event )
    {
        if ( event.key !== 'Alt' )
            return;

        const alone = altAlone;

        altAlone = false;

        if ( !alone || menus.length === 0 )
        {
            if ( !entered )
                root.classList.remove( 'keyed' );

            return;
        }

        // Alt alone, as Windows reads it: into the bar, or out of it again.
        if ( entered || open >= 0 )
            leave();
        else
            enter( 0 );
    }

    // A click anywhere outside the bar and its menu closes the menu, as does the window losing focus.
    function onPointerDown( event )
    {
        if ( ( open >= 0 || entered ) && !root.contains( event.target ) )
            leave();
    }

    function onBlur()
    {
        altAlone = false;

        if ( open >= 0 || entered )
            leave();
        else
            root.classList.remove( 'keyed' );
    }

    function listen()
    {
        document.addEventListener( 'keydown', onKeyDown, true );
        document.addEventListener( 'keyup', onKeyUp, true );
        document.addEventListener( 'pointerdown', onPointerDown, true );
        window.addEventListener( 'blur', onBlur );
    }

    function isOpen()
    {
        return open >= 0 || entered;
    }

    return { render, listen, isOpen };
}
