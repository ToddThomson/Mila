// The head of the conversation with Mila on a place, in the main area above its transcript and never in a side panel
// (Todd, 2026-12-12: "The conversation always occurs within the main content area"). It names the conversation and where
// it lives, with New conversation, which gives the main area back to the place. Open as a whole chat went the same day
// (Todd: "the diagonal arrow. There is no purpose to it"), the conversation being in the main area already.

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
    const fresh = iconButton( 'quiet-icon', 'plus', 'New conversation', 'new-conversation' );

    context.append( title, placement );
    clear( head );
    head.append( context, fresh );

    function onClick( event )
    {
        const target = event.target.closest( '[data-action]' );

        if ( target === null )
            return;

        if ( target.dataset.action === 'new-conversation' )
            actions.newConversation();
    }

    head.addEventListener( 'click', onClick );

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
    }

    return { render };
}
