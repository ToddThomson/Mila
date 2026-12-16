// The conversation's two controls, at its top right over the transcript, in the main area and never in a side panel
// (Todd, 2026-12-12: "The conversation always occurs within the main content area"). New chat ends this one; Hide gives
// the main area back to the place, as Esc does (AssistantMasterSession.md 7). The chat's name and project are not
// repeated here: the Project Explorer marks the chat shown and renames it, and the input names the project (Todd,
// 2026-12-16: the head was thick with what is already shown). Under a project's app the head is also the line between
// the app and the chat, with room either side, which the person drags to share the area between them (Todd, the same day).

import { element, iconButton, clear } from '../dom.js';
import { conversationShowsExchange } from '../state.js';

const shareKey = 'mila.conversation.app-share';

/** The app's share of the height it and the chat divide, within bounds that leave both of them usable. */
export function clampAppShare( share )
{
    if ( !Number.isFinite( share ) )
        return 0.6;

    return Math.min( 0.85, Math.max( 0.2, share ) );
}

function readShare( storage )
{
    try
    {
        const kept = storage?.getItem( shareKey );

        return clampAppShare( kept === null || kept === undefined ? Number.NaN : Number( kept ) );
    } catch {
        return clampAppShare( Number.NaN );
    }
}

function keepShare( storage, share )
{
    try
    {
        storage?.setItem( shareKey, String( share ) );
    } catch {
        // Not kept: the next start divides the area as it does at first.
    }
}

export function createDockView( head, actions, storage )
{
    const controls = element( 'div', 'conversation-controls' );
    const fresh = iconButton( 'quiet-icon', 'plus', 'New chat', 'new-conversation' );
    const fold = iconButton( 'quiet-icon', 'chevronDown', 'Hide (Esc)', 'fold-conversation' );
    const main = head.parentElement;
    let share = readShare( storage );
    let dragging = null;

    clear( head );
    controls.append( fresh, fold );
    head.append( controls );
    head.setAttribute( 'role', 'separator' );
    head.setAttribute( 'aria-orientation', 'horizontal' );
    head.setAttribute( 'aria-label', 'Divider between the app and the chat' );

    function apply()
    {
        main.style.setProperty( '--app-share', String( share ) );
        main.style.setProperty( '--chat-share', String( 1 - share ) );
        head.setAttribute( 'aria-valuenow', String( Math.round( share * 100 ) ) );
    }

    apply();

    head.addEventListener( 'click', ( event ) =>
    {
        const target = event.target.closest( '[data-action]' );

        if ( target === null )
            return;

        if ( target.dataset.action === 'new-conversation' )
            actions.newConversation();

        if ( target.dataset.action === 'fold-conversation' )
            actions.dispatch( { type: 'conversation.fold' } );
    } );

    // The app above and the chat below divide what lies between the app's top and the chat's bottom.
    function resizable()
    {
        return main.closest( '.app' )?.matches( '[data-mode="app"].conversing' ) === true;
    }

    head.addEventListener( 'pointerdown', ( event ) =>
    {
        if ( event.button !== 0 || event.target.closest( '.conversation-controls' ) !== null || !resizable() )
            return;

        const above = main.querySelector( '.app-view' ).getBoundingClientRect();
        const below = main.querySelector( '.transcript-scroll' ).getBoundingClientRect();

        event.preventDefault();
        head.setPointerCapture( event.pointerId );
        dragging = { top: above.top, height: below.bottom - above.top - head.getBoundingClientRect().height };
        head.classList.add( 'resizing' );
        document.body.classList.add( 'resizing-split' );
    } );

    head.addEventListener( 'pointermove', ( event ) =>
    {
        if ( dragging === null || dragging.height <= 0 )
            return;

        share = clampAppShare( ( event.clientY - dragging.top ) / dragging.height );
        apply();
    } );

    function finish( event )
    {
        if ( dragging === null )
            return;

        dragging = null;
        head.classList.remove( 'resizing' );
        document.body.classList.remove( 'resizing-split' );

        if ( head.hasPointerCapture( event.pointerId ) )
            head.releasePointerCapture( event.pointerId );

        keepShare( storage, share );
    }

    head.addEventListener( 'pointerup', finish );
    head.addEventListener( 'pointercancel', finish );

    head.addEventListener( 'keydown', ( event ) =>
    {
        const step = event.key === 'ArrowDown' ? 0.05 : event.key === 'ArrowUp' ? -0.05 : 0;

        if ( step === 0 || event.target !== head || !resizable() )
            return;

        event.preventDefault();
        share = clampAppShare( share + step );
        apply();
        keepShare( storage, share );
    } );

    function render( state )
    {
        fresh.hidden = !conversationShowsExchange( state );
        fold.hidden = !conversationShowsExchange( state );
        head.tabIndex = resizable() ? 0 : -1;
    }

    return { render };
}
