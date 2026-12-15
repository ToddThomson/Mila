// The Mila bar (AssistantInterface.md 5.1): a growing text box with Mila's mark, attachment chips above it, and Send
// that becomes Stop while a reply is written. In a chat it is the reply box; elsewhere what is typed goes on with the
// conversation begun here, or begins a chat. A file dropped anywhere on the main pane attaches.

import { element, iconButton, setIcon, clear, previewOrIcon, milaMark } from '../dom.js';
import { isBusy, barProject, chatEnded, onboardingRunning, conversationShowsExchange, otherChat, projectNamedIn,
    messageFocus, chatContext, currentChat } from '../state.js';
import { barPrompt } from '../format.js';

const maximumRows = 12;

const imageTypes = [ 'image/png', 'image/jpeg' ];
const audioTypes = [ 'audio/wav', 'audio/x-wav', 'audio/wave' ];

export function createComposerView( root, dropZone, actions )
{
    const form = element( 'form', 'composer' );
    // Work going on in the conversation folded back to the place, a word over the input: a click raises it
    // (AssistantMasterSession.md 7).
    const other = element( 'button', 'other-chat' );
    const otherIcon = element( 'span', 'other-chat-icon' );
    const otherStatus = element( 'span', 'other-chat-status' );
    const chips = element( 'div', 'attachment-chips' );
    const input = element( 'textarea', 'composer-input' );
    const line = element( 'div', 'composer-line' );
    const row = element( 'div', 'composer-row' );
    const attach = iconButton( 'quiet-icon attach-button', 'attach', 'Attach a file', 'attach' );
    const hint = element( 'span', 'composer-hint' );
    // Where Mila looks, named quietly: the place's project or the Workspace, or, as a chip, a project the message names
    // (AssistantMasterSession.md 4.2, 7).
    const focusMark = element( 'span', 'composer-focus' );
    const focusName = element( 'span', 'composer-focus-name' );
    const focusRemove = iconButton( 'quiet-icon chip-remove', 'close', 'Not this project', 'remove-focus' );
    const submit = iconButton( 'send-button', 'send', 'Send', 'submit' );
    const picker = element( 'input', 'file-picker' );
    const dropOverlay = element( 'div', 'drop-overlay' );
    const dropLabel = element( 'span', 'drop-label', 'Drop to attach' );
    let nextAttachmentNumber = 1;
    let lastAttachments = null;
    let attachRefusal = null;
    let shownBusy = null;
    let shownOther = null;
    // The project chip the person set aside, until the message no longer names it.
    let setAside = null;
    let shownFocus = null;

    other.type = 'button';
    other.hidden = true;
    other.addEventListener( 'animationend', () => other.classList.remove( 'lit' ) );
    setIcon( otherIcon, 'chats' );
    other.append( otherIcon, otherStatus );
    input.rows = 1;
    input.setAttribute( 'aria-label', 'Message' );
    picker.type = 'file';
    picker.multiple = true;
    picker.hidden = true;
    dropOverlay.hidden = true;
    dropOverlay.append( dropLabel );
    focusRemove.type = 'button';
    focusMark.append( focusName, focusRemove );
    row.append( attach, focusMark, hint, submit );
    line.append( milaMark( 'composer-mark' ), input );
    form.append( other, chips, line, row );
    root.append( form, picker );
    dropZone.append( dropOverlay );

    function resize()
    {
        input.style.height = 'auto';

        const style = window.getComputedStyle( input );
        const lineHeight = parseFloat( style.lineHeight );
        const limit = lineHeight * maximumRows;
        const height = Math.min( input.scrollHeight, limit );

        input.style.height = height + 'px';
    }

    function submitTurn()
    {
        const state = actions.getState();
        const text = input.value.trim();

        if ( isBusy( state ) || text.length === 0 || state.session === null || state.session.model === null )
            return;

        const attachmentIds = state.attachments.filter( ( attachment ) => attachment.status !== 'refused' ).map( ( attachment ) => attachment.id );

        actions.sendTurn( text, attachmentIds, messageFocus( state, text, setAside ) );
        input.value = '';
        setAside = null;
        resize();
        renderFocus( actions.getState() );
    }

    function stopTurn()
    {
        actions.stopTurn();
    }

    function onSubmit( event )
    {
        event.preventDefault();

        const state = actions.getState();

        // In a chat viewed while the active one's reply runs, Send waits for that reply; nothing there is stopped (4.7).
        if ( isBusy( state ) && state.viewing === null )
        {
            stopTurn();

            return;
        }

        submitTurn();
    }

    function onKeyDown( event )
    {
        if ( event.key !== 'Enter' || event.shiftKey || event.isComposing )
            return;

        event.preventDefault();
        submitTurn();
    }

    function kindOf( file )
    {
        if ( imageTypes.includes( file.type ) )
            return 'image';

        if ( audioTypes.includes( file.type ) )
            return 'audio';

        return null;
    }

    function addFile( file )
    {
        const identifier = 'attachment-' + nextAttachmentNumber;
        nextAttachmentNumber = nextAttachmentNumber + 1;

        const kind = kindOf( file );
        const path = actions.pathForFile( file );
        const request = { type: 'attachment.add', attachment_id: identifier, kind, name: file.name, path };
        const reason = localRefusal( kind, path );

        if ( reason === null )
        {
            // The preview stays in the page: the session reads the file from its path.
            const previewUrl = kind === 'image' ? URL.createObjectURL( file ) : null;
            const shown = { ...request, previewUrl };

            actions.dispatch( shown );
            actions.transmit( request );

            return;
        }

        const refusal = { type: 'attachment.refused', attachment_id: identifier, reason };

        actions.dispatch( request );
        actions.dispatch( refusal );
    }

    /**
     * What the page can refuse without asking: a file of no kind a model reads, or one that is
     * not on this computer, such as a picture dragged out of a web page.
     */
    function localRefusal( kind, path )
    {
        if ( kind === null )
            return 'Only PNG and JPEG images and WAV audio can be attached.';

        if ( path === null )
            return 'Only files saved on this computer can be attached.';

        return null;
    }

    function addFiles( files )
    {
        if ( attachRefusal !== null )
            return;

        for ( const file of files )
            addFile( file );
    }

    function onAttachClick()
    {
        if ( attachRefusal !== null )
            return;

        picker.click();
    }

    function onPickerChange()
    {
        const files = Array.from( picker.files );

        addFiles( files );
        picker.value = '';
    }

    function onChipClick( event )
    {
        const target = event.target.closest( '[data-action="remove-attachment"]' );

        if ( target === null )
            return;

        const identifier = target.dataset.identifier;
        const removed = actions.getState().attachments.find( ( attachment ) => attachment.id === identifier );
        const message = { type: 'attachment.remove', attachment_id: identifier };

        if ( removed !== undefined && removed.previewUrl !== null )
            URL.revokeObjectURL( removed.previewUrl );

        actions.send( message );
    }

    function hasFiles( event )
    {
        return event.dataTransfer !== null && event.dataTransfer.types.includes( 'Files' );
    }

    function onDragOver( event )
    {
        if ( !hasFiles( event ) )
            return;

        event.preventDefault();
        dropOverlay.hidden = false;
        dropOverlay.classList.toggle( 'refused', attachRefusal !== null );
        dropLabel.textContent = attachRefusal === null ? 'Drop to attach' : attachRefusal;
    }

    function onDragLeave( event )
    {
        if ( event.relatedTarget === null || !dropZone.contains( event.relatedTarget ) )
            dropOverlay.hidden = true;
    }

    function onDrop( event )
    {
        if ( !hasFiles( event ) )
            return;

        event.preventDefault();
        dropOverlay.hidden = true;

        const files = Array.from( event.dataTransfer.files );
        addFiles( files );
    }

    function onOtherClick()
    {
        if ( otherChat( actions.getState() ) !== null )
            actions.dispatch( { type: 'conversation.raise' } );
    }

    // A click into the input raises the conversation over the place, which the Navigator's Chat did before it went (Todd,
    // 2026-12-15); Escape or a click into the place folds it again. A click, not focus, so a fold that leaves the caret
    // here stays folded. Only this place's chat rises: one kept elsewhere is not this place's, and what is written here
    // begins a chat of its own.
    function onInputPointerDown()
    {
        const state = actions.getState();
        const here = state.viewing !== null || chatContext( state, currentChat( state ) ) === barProject( state );

        if ( here && state.transcript.length > 0 && state.place !== 'chat' && !conversationShowsExchange( state ) )
            actions.dispatch( { type: 'conversation.raise' } );
    }

    function onFocusRemove()
    {
        setAside = projectNamedIn( actions.getState(), input.value );
        renderFocus( actions.getState() );
        input.focus();
    }

    function onInput()
    {
        resize();

        const state = actions.getState();

        if ( setAside !== null && projectNamedIn( state, input.value ) !== setAside )
            setAside = null;

        renderFocus( state );
    }

    form.addEventListener( 'submit', onSubmit );
    focusRemove.addEventListener( 'click', onFocusRemove );
    other.addEventListener( 'click', onOtherClick );
    input.addEventListener( 'pointerdown', onInputPointerDown );
    input.addEventListener( 'keydown', onKeyDown );
    input.addEventListener( 'input', onInput );
    attach.addEventListener( 'click', onAttachClick );
    picker.addEventListener( 'change', onPickerChange );
    chips.addEventListener( 'click', onChipClick );
    dropZone.addEventListener( 'dragover', onDragOver );
    dropZone.addEventListener( 'dragleave', onDragLeave );
    dropZone.addEventListener( 'drop', onDrop );
    submit.type = 'submit';

    function buildChip( attachment )
    {
        const chip = element( 'span', 'attachment-chip' );
        const icon = element( 'span', 'attachment-icon' );
        const name = element( 'span', 'attachment-name', attachment.name );
        const removeLabel = 'Remove ' + attachment.name;
        const remove = iconButton( 'quiet-icon chip-remove', 'close', removeLabel, 'remove-attachment' );

        chip.classList.toggle( 'refused', attachment.status === 'refused' );
        chip.classList.toggle( 'pending', attachment.status === 'pending' );
        chip.title = attachment.status === 'refused' ? attachment.reason : attachment.name;
        remove.dataset.identifier = attachment.id;
        setIcon( icon, attachment.kind === 'audio' ? 'audio' : 'image' );
        chip.append( previewOrIcon( attachment, icon ), name, remove );

        return chip;
    }

    function renderChips( state )
    {
        if ( state.attachments === lastAttachments )
            return;

        lastAttachments = state.attachments;
        clear( chips );

        for ( const attachment of state.attachments )
        {
            const chip = buildChip( attachment );
            chips.append( chip );
        }

        chips.hidden = state.attachments.length === 0;
    }

    /**
     * Why attach is off for this model, in the reader's words, or null when it is on.
     */
    function refusalFor( session )
    {
        if ( session === null || session.model === null )
            return 'Load a model to attach files.';

        if ( session.modalities.length === 0 )
            return session.model + ' reads text only, so it cannot take images or audio.';

        return null;
    }

    function acceptFor( session )
    {
        const accepted = [];

        if ( session !== null && session.modalities.includes( 'image' ) )
            accepted.push( ...imageTypes );

        if ( session !== null && session.modalities.includes( 'audio' ) )
            accepted.push( ...audioTypes );

        return accepted.join( ',' );
    }

    function render( state )
    {
        // A reply under way in the active chat is this bar's to stop only in that chat; in one viewed, Send waits (4.7).
        const elsewhere = isBusy( state ) && state.viewing !== null;
        const busy = isBusy( state ) && !elsewhere;
        const session = state.session;
        const loaded = session !== null && session.model !== null;

        attachRefusal = refusalFor( session );
        attach.classList.toggle( 'disabled', attachRefusal !== null );
        attach.setAttribute( 'aria-disabled', attachRefusal === null ? 'false' : 'true' );
        attach.title = attachRefusal === null ? 'Attach an image or audio clip' : attachRefusal;
        picker.accept = acceptFor( session );

        const project = state.projects.find( ( candidate ) => candidate.id === barProject( state ) ) ?? null;

        // The workspace shows while the remembered model loads (Todd, 2026-11-30: "Load a model to start a conversation"
        // then "is wrong"), so a model on its way is said as one, not asked for. So is the setup's model, which a launch
        // part way through the interview reads the hub for before it loads (Todd's walk, 2026-12-01).
        const waiting = session !== null && ( Boolean( session.loading ) || onboardingRunning( state ) );

        // Going on with the conversation shown, it is a reply, wherever the person is (Todd's review, 2026-12-10).
        const replying = state.place !== 'chat' && conversationShowsExchange( state );

        input.placeholder = !loaded ? ( waiting ? 'Getting Mila ready…' : 'Load a model to start a conversation' )
            : replying ? 'Reply to Mila'
            : barPrompt( project === null ? state.place : 'project', project === null ? null : project.name, state.askingForProject, chatEnded( state ) );
        input.disabled = !loaded;
        submit.disabled = elsewhere;
        hint.hidden = elsewhere;

        // Drawn only when it changes: a reply renders every frame, and an icon replaced between a press and its release
        // leaves Chromium no element to click, so Stop did nothing while a reply streamed (Todd's walk 10, 2026-11-28).
        if ( busy !== shownBusy )
        {
            shownBusy = busy;
            setIcon( submit, busy ? 'stop' : 'send' );
            submit.classList.toggle( 'stop', busy );
            submit.setAttribute( 'aria-label', busy ? 'Stop' : 'Send' );
            submit.title = busy ? 'Stop (Esc)' : 'Send (Enter)';
            hint.textContent = busy ? 'Esc stops the reply' : 'Shift+Enter for a new line';
        }

        renderChips( state );
        renderOther( state );
        renderFocus( state );
    }

    function renderFocus( state )
    {
        const named = projectNamedIn( state, input.value );
        const chip = named !== null && named !== setAside;
        const focus = messageFocus( state, input.value, setAside );
        const project = state.projects.find( ( candidate ) => candidate.id === focus ) ?? null;
        // In the Workspace the input says nothing: it is open to anything (Todd, 2026-12-15).
        const name = project === null ? '' : project.name;
        const loaded = state.session !== null && state.session.model !== null;
        const key = [ name, chip, loaded ].join( '\n' );

        if ( key === shownFocus )
            return;

        shownFocus = key;
        focusMark.hidden = !loaded || project === null;
        focusMark.classList.toggle( 'named', chip );
        focusRemove.hidden = !chip;
        focusName.textContent = name;
        focusMark.title = name;
    }

    // A state in a word (CLAUDE.md, Mila Assistant's UI): none for a conversation at rest.
    const statusWords = { working: 'Working', waiting: 'Needs you', replied: 'Replied' };

    function renderOther( state )
    {
        const chat = otherChat( state );
        const key = chat === null ? null : [ chat.id, chat.status ].join( '\n' );

        if ( key === shownOther )
            return;

        const was = other.dataset.status;

        shownOther = key;
        other.hidden = chat === null;

        if ( chat === null )
            return;

        // A reply ended away from it: the line lights once, the event the person may want to go back for.
        if ( chat.status === 'replied' && was !== 'replied' )
        {
            other.classList.remove( 'lit' );
            void other.offsetWidth;
            other.classList.add( 'lit' );
        }

        otherStatus.textContent = statusWords[ chat.status ];
        other.dataset.status = chat.status;
        other.title = chat.title;
        other.setAttribute( 'aria-label', statusWords[ chat.status ] + ', ' + chat.title );
    }

    function focus()
    {
        input.focus();
    }

    /** Words put in the bar for the person to go on from, the caret after them; nothing is sent. */
    function prefill( text )
    {
        if ( input.disabled )
            return;

        input.value = text;
        onInput();
        input.focus();
        input.setSelectionRange( text.length, text.length );
    }

    /**
     * Type a message and send it, as a person would. Used by the mock's scenario menu.
     */
    function play( text )
    {
        input.value = text;
        onInput();
        submitTurn();
    }

    return { render, focus, prefill, play, addFiles };
}
