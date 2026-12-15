// The head of the conversation with Mila on a place, in the main area above its transcript and never in a side panel
// (Todd, 2026-12-12: "The conversation always occurs within the main content area"). It names the conversation and where
// it lives, with New conversation, which gives the main area back to the place. Open as a whole chat went the same day
// (Todd: "the diagonal arrow. There is no purpose to it"), the conversation being in the main area already. A double
// click on the name renames a kept chat (Todd, 2026-12-13: "We still cannot name a chat!"). The conversation rises over
// the place when the person sends or Mila replies, and its fold gives the place back (AssistantMasterSession.md 7).

import { element, iconButton, clear } from '../dom.js';
import { currentChat, projectOfChat, openChatProject, conversationShowsExchange, barProject } from '../state.js';

/**
 * What the head says: the conversation's name once it is a kept chat, else *Mila*; and where it lives, the Workspace or
 * its project -- for one not yet begun, where the next message begins it.
 */
export function conversationHeading( state )
{
    const showing = conversationShowsExchange( state );
    const chat = showing ? currentChat( state ) : null;
    const project = showing
        ? ( chat === null ? openChatProject( state ) : projectOfChat( state, chat ) )
        : state.projects.find( ( candidate ) => candidate.id === barProject( state ) ) ?? null;

    return { title: chat !== null && chat.named !== false ? chat.title : 'Mila', where: project === null ? 'Workspace' : project.name };
}

export function createDockView( head, actions )
{
    const context = element( 'div', 'conversation-context' );
    const title = element( 'div', 'conversation-title' );
    const placement = element( 'div', 'conversation-placement' );
    const fresh = iconButton( 'quiet-icon', 'plus', 'New chat', 'new-conversation' );
    const fold = iconButton( 'quiet-icon', 'chevronDown', 'Hide (Esc)', 'fold-conversation' );

    // The chat being renamed here, and the field its name is typed in, or null.
    let renaming = null;
    let field = null;

    context.append( title, placement );
    clear( head );
    head.append( context, fresh, fold );

    function onClick( event )
    {
        const target = event.target.closest( '[data-action]' );

        if ( target === null )
            return;

        if ( target.dataset.action === 'new-conversation' )
            actions.newConversation();

        if ( target.dataset.action === 'fold-conversation' )
            actions.dispatch( { type: 'conversation.fold' } );
    }

    /** A kept chat's name, typed in place of it; the input's own chat is named when it is kept. */
    function startRename()
    {
        const state = actions.getState();
        const chat = conversationShowsExchange( state ) ? currentChat( state ) : null;

        if ( chat === null || renaming !== null )
            return;

        renaming = chat.id;
        field = element( 'input', 'conversation-title-input' );
        field.value = chat.named === false ? '' : chat.title;
        field.setAttribute( 'aria-label', 'Name of this chat' );
        title.hidden = true;
        context.insertBefore( field, title );
        field.focus();
        field.select();
    }

    /** A name typed is the person's own; an empty one, or Escape, keeps the chat's name. */
    function finishRename( keep )
    {
        if ( renaming === null )
            return;

        const identifier = renaming;
        const typed = field.value.trim();

        renaming = null;
        field.remove();
        field = null;
        title.hidden = false;

        if ( keep && typed.length > 0 )
            actions.send( { type: 'conversation.rename', id: identifier, title: typed } );
    }

    head.addEventListener( 'click', onClick );
    title.addEventListener( 'dblclick', startRename );
    context.addEventListener( 'keydown', ( event ) =>
    {
        if ( field === null || event.target !== field || ( event.key !== 'Enter' && event.key !== 'Escape' ) )
            return;

        event.preventDefault();
        finishRename( event.key === 'Enter' );
    } );
    context.addEventListener( 'focusout', ( event ) =>
    {
        if ( field !== null && event.target === field )
            finishRename( true );
    } );

    function render( state )
    {
        const heading = conversationHeading( state );

        if ( title.textContent !== heading.title )
        {
            title.textContent = heading.title;
            title.title = heading.title;
        }

        if ( placement.textContent !== heading.where )
            placement.textContent = heading.where;

        fresh.hidden = !conversationShowsExchange( state );
        fold.hidden = !conversationShowsExchange( state );
    }

    return { render, startRename };
}
