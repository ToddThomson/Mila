// A chat with the pane to itself (AssistantInterface.md 4.7): Chat, its title, where it is and when, above its
// conversation.

import { element, button, clear } from '../dom.js';
import { currentChat, projectOfChat, openChatProject, shownSession } from '../state.js';
import { whenLabel, folderName, unnamedTitle, titleHint } from '../format.js';

export function createChatHeadView( root, actions )
{
    let lastKey = '';

    // The chat whose title is being renamed here, or null.
    let renaming = null;

    root.addEventListener( 'click', ( event ) =>
    {
        const target = event.target.closest( '[data-action]' );

        if ( target === null )
            return;

        if ( target.dataset.action === 'open-reach' )
            actions.openPlace( 'reach' );

        if ( target.dataset.action === 'focus-project' )
            actions.focusProject( target.dataset.project );

        if ( target.dataset.action === 'rename-chat' )
        {
            renaming = target.dataset.identifier;
            lastKey = '';
            render( actions.getState() );
            root.querySelector( '.chat-title-input' )?.select();
        }
    } );

    // A double click on the title names the chat, as the platform names a file (Todd, 2026-12-13: "We still cannot name a
    // chat!").
    root.addEventListener( 'dblclick', ( event ) =>
    {
        const heading = event.target.closest( '.chat-title' );
        const chat = currentChat( actions.getState() );

        if ( heading === null || heading.tagName === 'INPUT' || chat === null )
            return;

        event.preventDefault();
        renaming = chat.id;
        lastKey = '';
        render( actions.getState() );
        root.querySelector( '.chat-title-input' )?.select();
    } );

    /** A name typed in the head is the person's own; an empty one, or Escape, keeps the chat's name. */
    function finishRename( input, keep )
    {
        const identifier = renaming;
        const title = input.value.trim();

        renaming = null;
        lastKey = '';

        if ( keep && identifier !== null && title.length > 0 )
            actions.send( { type: 'conversation.rename', id: identifier, title } );

        render( actions.getState() );
    }

    root.addEventListener( 'keydown', ( event ) =>
    {
        if ( !event.target.classList.contains( 'chat-title-input' ) )
            return;

        if ( event.key === 'Enter' || event.key === 'Escape' )
        {
            event.preventDefault();
            finishRename( event.target, event.key === 'Enter' );
        }
    } );

    root.addEventListener( 'focusout', ( event ) =>
    {
        if ( event.target.classList.contains( 'chat-title-input' ) && renaming !== null )
            finishRename( event.target, true );
    } );

    function render( state )
    {
        const chat = currentChat( state );
        const project = chat === null ? openChatProject( state ) : projectOfChat( state, chat );
        const now = new Date();
        const unnamed = chat === null || chat.named === false;
        const title = unnamed ? unnamedTitle( project !== null ) : chat.title;
        const hint = unnamed ? titleHint( state.transcript ) : '';
        const parts = [];
        const session = shownSession( state );
        const folder = session === null ? null : session.folder;

        // A folder is read until the person allows a change in it.
        if ( folder )
            parts.push( ( session.folder_access === 'read_write' ? 'Working in ' : 'Reading ' ) + folderName( folder ) );

        if ( chat !== null )
            parts.push( whenLabel( chat.updated, now ) );

        const namedBy = chat === null ? null : chat.named_by ?? null;
        const key = JSON.stringify( [ title, hint, project === null ? null : [ project.id, project.name ], parts, folder, namedBy, renaming ] );

        if ( key === lastKey )
            return;

        lastKey = key;
        clear( root );

        const placement = element( 'div', 'chat-placement' );

        // Where it is: *In Kyoto in November*, which brings the project into focus, or *Not in a project*.
        if ( project === null )
        {
            placement.append( 'Not in a project' );
        }
        else
        {
            const opener = button( 'link', project.name, 'focus-project' );
            opener.dataset.project = project.id;
            placement.append( 'In ', opener );
        }

        for ( const part of parts )
            placement.append( ' · ' + part );

        if ( folder )
        {
            placement.title = folder;
            placement.append( ' · ', button( 'link', 'What Mila can reach', 'open-reach' ) );
        }

        root.append( element( 'div', 'eyebrow', 'Chat' ), titleOf( chat, title, namedBy, hint ), placement );
    }

    /**
     * The title, and who named it when Mila did, with Rename beside it (Todd's walk 15, 2026-11-29: "it is not clear
     * who/what proposed the chat name"). Only Mila or the person names a chat (AssistantInterface.md 4.7).
     */
    function titleOf( chat, title, namedBy, hint )
    {
        if ( chat !== null && renaming === chat.id )
        {
            const input = element( 'input', 'chat-title chat-title-input' );

            input.value = title;
            input.setAttribute( 'aria-label', 'Name of this chat' );

            return input;
        }

        const row = element( 'div', 'chat-title-row' );

        row.append( element( 'h1', 'chat-title', title ) );

        if ( hint.length > 0 )
            row.append( element( 'span', 'chat-title-hint', hint ) );

        if ( chat !== null && namedBy === 'mila' )
        {
            const rename = button( 'link', 'Rename', 'rename-chat' );

            rename.dataset.identifier = chat.id;
            row.append( element( 'span', 'chat-named-by', 'Named by Mila' ), rename );
        }

        return row;
    }

    return { render };
}
