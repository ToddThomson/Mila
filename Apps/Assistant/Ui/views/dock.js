// The conversation with Mila beside the place, in a dock site, holding the window's one input (Todd's review,
// 2026-12-10: risen over a project's page it covered the page, and the bar under the page beside it read as a second
// chat). Its head names the conversation and where it lives, with Open as a whole chat and New conversation; it is never
// closed, since the input is in it. The conversation itself is the transcript, which the page moves here while it shows.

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
    const expand = iconButton( 'quiet-icon', 'expand', 'Open as a whole chat', 'expand-conversation' );
    const fresh = iconButton( 'quiet-icon', 'plus', 'New conversation', 'new-conversation' );

    context.append( title, placement );
    clear( head );
    head.append( context, expand, fresh );

    function onClick( event )
    {
        const target = event.target.closest( '[data-action]' );

        if ( target === null )
            return;

        const action = target.dataset.action;

        if ( action === 'expand-conversation' )
            actions.openPlace( 'chat' );

        if ( action === 'new-conversation' )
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

        const showing = conversationShowsExchange( state );

        expand.hidden = !showing;
        fresh.hidden = !showing;
    }

    return { render };
}
