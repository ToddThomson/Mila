// The conversation: user turns, assistant turns built from their blocks in order of occurrence,
// and the session's quiet lines. An entry or a block is rebuilt only when the reducer gave it a
// new object, so a streamed token touches one element.

import { element, button, iconButton, setIcon, clear, previewOrIcon, stepMark } from '../dom.js';
import { renderMarkdown } from '../markdown.js';
import { summarizeTurn, isBusy, emptyScreen, setupPane, planRunSections } from '../state.js';
import { thoughtLabel, statsLine, finishNotice, readableJson, readableArguments, namedLine, formatBytes, modelTitle, approvalWords, folderName, planProgress,
    gatheredLine, compactionLine, compactionDetail } from '../format.js';

const stickDistance = 80;

export function createTranscriptView( scroller, container, actions )
{
    const records = new Map();
    const emptyState = element( 'div', 'empty-state' );
    const waiting = element( 'div', 'turn assistant waiting' );
    let lastLength = 0;
    let showingEmpty = false;

    // Whether the person is at the latest turn, kept from their own scrolling: the bar growing under the transcript --
    // a plan appearing, the message box taking more lines -- moves no scroll position, so it cannot say they left it.
    let following = true;

    waiting.append( readingLine() );

    function nearBottom()
    {
        const remaining = scroller.scrollHeight - scroller.scrollTop - scroller.clientHeight;

        return remaining < stickDistance;
    }

    function onClick( event )
    {
        const target = event.target.closest( '[data-action]' );

        if ( target === null || !container.contains( target ) )
            return;

        const action = target.dataset.action;

        if ( action === 'toggle' )
            actions.toggleExpanded( target.dataset.identifier );

        if ( action === 'copy-code' )
            copyCode( target );

        if ( action === 'copy-reply' )
            copyReply( target );

        if ( action === 'open-made-file' )
            actions.openCreation( actions.getState().conversationId, { path: target.dataset.path } );

        if ( action === 'tool-decision' )
        {
            const place = target.dataset.placeView === undefined ? undefined
                : { view: target.dataset.placeView, id: target.dataset.placeId === '' ? null : target.dataset.placeId };

            actions.decideTool( target.dataset.turn, target.dataset.call, target.dataset.decision, target.dataset.folder, place );
        }

        if ( action === 'choose-folder' )
            actions.chooseFolder( target.dataset.turn, target.dataset.call );

        if ( action === 'offer-open-project' )
            actions.openProject( target.dataset.project );

        if ( action === 'load-model' )
        {
            const message = { type: 'model.load', name: target.dataset.name, quantization: null };
            actions.send( message );
        }

        // The publisher is asked only when the person says to, there or here (AssistantOnboarding.md 4.2).
        if ( action === 'open-models' )
            actions.openSettings( 'models' );

    }

    function copyReply( target )
    {
        const record = records.get( target.dataset.identifier );

        if ( record === undefined )
            return;

        const text = replyText( record.entry );
        copyText( text, target );
    }

    container.addEventListener( 'click', onClick );
    scroller.addEventListener( 'scroll', () => { following = nearBottom(); } );

    /** The bar changed height: a person who was at the latest turn stays there, never with it under the bar. */
    function keepToEnd()
    {
        if ( following && !showingEmpty )
            scroller.scrollTop = scroller.scrollHeight;
    }

    function render( state, surface )
    {
        // The first-run setup is a sheet over the window (views/setup.js): what was said before it ends waits here,
        // shown once it ends.
        if ( setupPane( state ) !== null )
        {
            placeChildren( container, [] );

            return;
        }

        const stick = following;
        const seen = new Set();
        const children = [];

        // The plan a reply works through: the latest proposed before it or in it, whose steps name its sections.
        let plan = null;
        const busy = state.transcript.some( ( entry ) => entry.kind === 'assistant' && entry.streaming );

        for ( const entry of state.transcript )
        {
            seen.add( entry.id );

            if ( entry.kind === 'assistant' )
            {
                const proposed = entry.blocks.filter( ( block ) => block.kind === 'tool' && block.name === 'propose_plan' && !block.isError ).pop();

                if ( proposed !== undefined )
                    plan = planSteps( proposed );
            }

            const record = renderEntry( entry, surface, plan, busy );
            children.push( record.element );
        }

        for ( const identifier of Array.from( records.keys() ) )
        {
            if ( !seen.has( identifier ) )
                records.delete( identifier );
        }

        const last = state.transcript.length > 0 ? state.transcript[ state.transcript.length - 1 ] : null;
        const awaitingReply = isBusy( state ) && last !== null && last.kind === 'user';

        if ( awaitingReply )
            children.push( waiting );

        if ( state.transcript.length === 0 )
        {
            renderEmptyState( state );
            children.push( emptyState );
        }

        placeChildren( container, children );

        // A screen asking for a model reads from the top, and keeps where the person scrolled to while it is redrawn;
        // only a conversation keeps to its latest turn.
        if ( state.transcript.length === 0 )
        {
            if ( !showingEmpty )
                scroller.scrollTop = 0;

            showingEmpty = true;
            lastLength = 0;

            return;
        }

        showingEmpty = false;

        const grew = state.transcript.length > lastLength;
        const sent = grew && last !== null && last.kind === 'user';
        lastLength = state.transcript.length;

        if ( stick || sent )
            scroller.scrollTop = scroller.scrollHeight;
    }

    function renderEmptyState( state )
    {
        clear( emptyState );

        const screen = emptyScreen( state );

        if ( screen === null )
            return;

        if ( screen === 'choose-model' )
        {
            renderChooseModel( state );

            return;
        }

        // A first run whose setup is done or refused at its load: the way to a model, as Settings has it.
        if ( screen === 'first-run' )
        {
            renderInstallModel();

            return;
        }

        // A conversation not yet begun shows nothing: the bar below is where it begins (AssistantInterface.md 5.1).
    }

    /** Why no model is loaded, when there is a reason: a load just refused, or the remembered model not opening. */
    function noModelReason( state )
    {
        if ( state.modelsError !== null && state.modelsError.during === 'load' )
            return state.modelsError.text;

        return state.session.no_model_reason;
    }

    /** Models are installed and none is loaded: each one a click from loading. */
    function renderChooseModel( state )
    {
        const heading = element( 'p', 'empty-heading', 'Choose a model to start' );
        const reason = noModelReason( state );
        const list = element( 'div', 'start-models' );

        emptyState.append( heading );

        // Why the person is asked: a refusal when a load was refused, else that nothing is loaded.
        if ( reason !== null )
        {
            const refusal = element( 'p', 'empty-detail start-refusal', reason );
            refusal.setAttribute( 'role', 'alert' );
            emptyState.append( refusal );
        }
        else
        {
            emptyState.append( element( 'p', 'empty-detail', 'Mila needs a model loaded to answer you.' ) );
        }

        for ( const model of state.installedModels )
        {
            const row = element( 'div', 'model-row' );
            const text = element( 'div', 'model-text' );
            const name = element( 'div', 'model-name', modelTitle( model ) );
            const facts = element( 'div', 'model-facts', formatBytes( model.size_bytes ) + ' · ' + model.quantization );
            const load = button( 'chip-button', 'Load', 'load-model' );

            load.dataset.name = model.name;
            text.append( name, facts );
            row.append( text, load );
            list.append( row );
        }

        const more = button( 'link-button', 'Install another model', 'open-models' );
        emptyState.append( list, more );
    }

    /** A first run whose setup is passed: the way to a model, without the suggestion. */
    function renderInstallModel()
    {
        const heading = element( 'p', 'empty-heading', 'Install a model to start' );
        const detail = element( 'p', 'empty-detail', 'Mila needs a model to answer you.' );
        const choose = button( 'link-button', 'Choose a model to install', 'open-models' );

        emptyState.append( heading, detail, choose );
    }

    function renderEntry( entry, surface, plan, busy )
    {
        const existing = records.get( entry.id );

        if ( entry.kind !== 'assistant' )
        {
            if ( existing !== undefined && existing.entry === entry )
                return existing;

            const built = buildSimpleEntry( entry );
            const record = { entry, element: built };
            records.set( entry.id, record );

            return record;
        }

        const record = existing !== undefined ? existing : createAssistantRecord( entry );
        updateAssistant( record, entry, surface, plan, busy );
        records.set( entry.id, record );

        return record;
    }

    /** The call @p identifier (a block id) scrolled to and marked for a moment; whether it is drawn. */
    function reveal( identifier )
    {
        const card = container.querySelector( '.tool-call[data-block="' + CSS.escape( identifier ) + '"]' );

        if ( card === null )
            return false;

        // A call in a folded step is shown with its step opened.
        const step = card.closest( '.plan-run-step:not(.open)' );

        if ( step !== null )
        {
            actions.toggleExpanded( step.dataset.step );
            step.classList.add( 'open' );
            step.querySelector( '.plan-run-body' ).hidden = false;
        }

        for ( const marked of container.querySelectorAll( '.tool-call.revealed' ) )
            marked.classList.remove( 'revealed' );

        card.scrollIntoView( { block: 'center' } );
        following = nearBottom();
        void card.offsetWidth;
        card.classList.add( 'revealed' );
        card.addEventListener( 'animationend', () => card.classList.remove( 'revealed' ), { once: true } );

        return true;
    }

    return { render, keepToEnd, reveal };
}

function placeChildren( container, children )
{
    for ( let index = 0; index < children.length; index = index + 1 )
    {
        const child = children[ index ];

        if ( container.children[ index ] !== child )
            container.insertBefore( child, container.children[ index ] || null );
    }

    while ( container.children.length > children.length )
        container.lastElementChild.remove();
}

// ---- User turns and quiet lines --------------------------------------------------------------

function buildSimpleEntry( entry )
{
    if ( entry.kind === 'user' )
        return buildUserTurn( entry );

    if ( entry.kind === 'error' )
        return element( 'p', 'notice error', entry.text );

    return element( 'p', 'notice', entry.text );
}

function buildUserTurn( entry )
{
    const turn = element( 'article', 'turn user' );

    if ( entry.attachments.length > 0 )
    {
        const strip = element( 'div', 'user-attachments' );

        for ( const attachment of entry.attachments )
        {
            const chip = buildAttachmentReference( attachment );
            strip.append( chip );
        }

        turn.append( strip );
    }

    const bubble = element( 'div', 'user-bubble', entry.text );
    turn.append( bubble );

    return turn;
}

function buildAttachmentReference( attachment )
{
    const chip = element( 'span', 'attachment-reference' );
    const icon = element( 'span', 'attachment-icon' );
    const name = element( 'span', 'attachment-name', attachment.name );

    setIcon( icon, attachment.kind === 'audio' ? 'audio' : 'image' );
    chip.append( previewOrIcon( attachment, icon ), name );

    return chip;
}

// ---- Assistant turns -------------------------------------------------------------------------

function createAssistantRecord( entry )
{
    const turn = element( 'article', 'turn assistant' );
    const body = element( 'div', 'turn-body' );
    const notice = element( 'p', 'finish-notice' );
    const footer = element( 'div', 'turn-footer' );
    const copy = iconButton( 'quiet-icon copy-reply', 'copy', 'Copy reply', 'copy-reply' );
    const stats = element( 'span', 'stats' );

    copy.dataset.identifier = entry.id;
    footer.append( copy, stats );
    turn.append( body, notice, footer );

    return { entry: null, element: turn, body, notice, footer, stats, blocks: new Map(), steps: new Map() };
}

/** @param busy Whether a reply is under way in this chat, which a plan's step in progress spins for. */
function updateAssistant( record, entry, surface, plan, busy )
{
    const lastIndex = entry.blocks.length - 1;
    const children = [];
    const indexOf = new Map( entry.blocks.map( ( block, index ) => [ block.id, index ] ) );

    const drawn = ( block ) =>
    {
        const live = entry.streaming && indexOf.get( block.id ) === lastIndex;

        return renderBlock( record, block, live, surface.expanded.has( block.id ), busy ).element;
    };

    // Before the first token, and after a call's result, the model is reading what it will answer.
    const last = entry.blocks.length > 0 ? entry.blocks[ entry.blocks.length - 1 ] : null;
    const reading = last === null || ( last.kind === 'tool' && last.result !== null );

    if ( entry.streaming && reading && record.readingLine === undefined )
        record.readingLine = readingLine();

    // A plan's run, one section a step (MilaAssistant.md 3.1): the step under way open while the reply runs, the others
    // folded, each opened or folded by the person from its line.
    const items = planRunSections( entry.id, entry.blocks, plan );
    const lastItem = items.length > 0 ? items[ items.length - 1 ] : null;

    for ( const item of items )
    {
        if ( item.kind === 'block' )
        {
            children.push( drawn( item.block ) );

            continue;
        }

        const working = entry.streaming && item === lastItem;
        const open = working !== surface.expanded.has( item.id );
        const built = record.steps.get( item.id ) ?? createStepRecord( item );
        const inside = item.blocks.map( drawn );

        // The model reads in the step it is working in.
        if ( working && entry.streaming && reading )
            inside.push( record.readingLine );

        updateStep( built, item, open, working );
        placeChildren( built.body, open ? inside : [] );
        record.steps.set( item.id, built );
        children.push( built.element );
    }

    if ( entry.streaming && reading && !( lastItem !== null && lastItem.kind === 'step' ) )
        children.push( record.readingLine );

    placeChildren( record.body, children );

    if ( record.entry === entry )
        return;

    record.entry = entry;
    record.element.classList.toggle( 'streaming', entry.streaming );

    const notice = entry.streaming ? null : finishNotice( entry.finish );
    record.notice.textContent = notice === null ? '' : notice;
    record.notice.hidden = notice === null;
    record.notice.classList.toggle( 'cancelled', entry.finish === 'cancelled' );

    // The app's line where words answered an offer is no reply to copy or keep.
    record.footer.hidden = entry.streaming || entry.app === true;

    const summary = summarizeTurn( entry );
    record.stats.textContent = statsLine( summary );
}

function renderBlock( record, block, live, expanded, busy )
{
    const existing = record.blocks.get( block.id );

    if ( existing !== undefined && existing.block === block && existing.live === live && existing.expanded === expanded && existing.busy === busy )
        return existing;

    const built = existing !== undefined ? existing : createBlockRecord( block );
    built.block = block;
    built.live = live;
    built.expanded = expanded;
    built.busy = busy;
    updateBlock( built, block, live, expanded, busy );
    record.blocks.set( block.id, built );

    return built;
}

function createBlockRecord( block )
{
    if ( block.kind === 'thought' )
        return createThoughtRecord( block );

    if ( block.kind === 'tool' )
        return createToolRecord( block );

    if ( block.kind === 'compaction' )
        return createCompactionRecord( block );

    if ( block.kind === 'app' )
        return { element: element( 'p', 'app-line' ) };

    const answer = element( 'div', 'answer markdown' );

    return { element: answer };
}

function updateBlock( built, block, live, expanded, busy )
{
    if ( block.kind === 'thought' )
    {
        updateThought( built, block, live, expanded );

        return;
    }

    if ( block.kind === 'tool' )
    {
        updateTool( built, block, expanded, busy );

        return;
    }

    if ( block.kind === 'compaction' )
    {
        updateCompaction( built, block, expanded );

        return;
    }

    if ( block.kind === 'app' )
    {
        built.element.textContent = block.text;

        return;
    }

    // No ring at the end of streaming text: the text moving is the sign of life.
    built.element.innerHTML = renderMarkdown( block.text );
}

// ---- Reading ---------------------------------------------------------------------------------

/** The ring and "Reading": the model taking in the message, or a call's result, before it writes. */
function readingLine()
{
    const line = element( 'div', 'reading' );
    const ring = element( 'span', 'caret' );

    ring.setAttribute( 'aria-hidden', 'true' );
    line.append( ring, element( 'span', 'reading-label', 'Reading' ) );

    return line;
}

// ---- A plan's steps, as the reply works through them ------------------------------------------

/** One step of a plan's run: a quiet line with its mark and its words, opening to what was done in it. */
function createStepRecord( item )
{
    const container = element( 'div', 'plan-run-step' );
    const toggle = button( 'plan-run-toggle', null, 'toggle' );
    const chevron = element( 'span', 'chevron' );
    const mark = stepMark( item.status, false );
    const label = element( 'span', 'plan-run-text' );
    const body = element( 'div', 'plan-run-body' );

    container.dataset.step = item.id;
    toggle.dataset.identifier = item.id;
    setIcon( chevron, 'chevronRight' );
    toggle.append( chevron, mark, label );
    container.append( toggle, body );

    return { element: container, toggle, mark, label, body, key: null };
}

function updateStep( built, item, open, working )
{
    built.element.classList.toggle( 'open', open );
    built.body.hidden = !open;
    built.toggle.setAttribute( 'aria-expanded', open ? 'true' : 'false' );

    const key = JSON.stringify( [ item.status, item.text, working ] );

    if ( built.key === key )
        return;

    built.key = key;
    built.element.classList.remove( 'done', 'skipped', 'in_progress' );
    built.element.classList.add( item.status );
    built.element.classList.toggle( 'working', working );

    const mark = stepMark( item.status, working );
    built.mark.replaceWith( mark );
    built.mark = mark;
    built.label.textContent = item.text;
}

// ---- Thought blocks --------------------------------------------------------------------------

function createThoughtRecord( block )
{
    const container = element( 'div', 'thought' );
    const toggle = button( 'thought-toggle', null, 'toggle' );
    const chevron = element( 'span', 'chevron' );
    const label = element( 'span', 'thought-label' );
    const caret = element( 'span', 'caret' );
    const body = element( 'div', 'thought-body markdown' );

    toggle.dataset.identifier = block.id;
    setIcon( chevron, 'chevronRight' );
    caret.setAttribute( 'aria-hidden', 'true' );
    toggle.append( caret, chevron, label );
    container.append( toggle, body );

    return { element: container, toggle, chevron, label, caret, body };
}

function updateThought( built, block, live, expanded )
{
    built.element.classList.toggle( 'open', expanded );
    built.element.classList.toggle( 'live', live );
    built.toggle.setAttribute( 'aria-expanded', expanded ? 'true' : 'false' );
    built.label.textContent = thoughtLabel( block, live );

    // While it is written the ring leads, in the chevron's place: ring, "Thinking", the count.
    built.caret.hidden = !live;
    built.chevron.hidden = live;
    built.body.hidden = !expanded;

    // A closed block is not kept current while it streams: opening it renders it whole.
    if ( !expanded )
        return;

    built.body.innerHTML = renderMarkdown( block.text );
}

// ---- Compaction ------------------------------------------------------------------------------

/** A compaction in the turn's flow, one line like a call, its numbers in its detail. */
function createCompactionRecord( block )
{
    const card = element( 'div', 'tool-call compaction-card' );
    const toggle = button( 'tool-toggle', null, 'toggle' );
    const icon = element( 'span', 'tool-icon' );
    const summary = element( 'span', 'tool-summary' );
    const status = element( 'span', 'tool-status' );
    const chevron = element( 'span', 'chevron' );
    const detail = element( 'div', 'tool-detail' );
    const body = element( 'pre', 'tool-text' );

    toggle.dataset.identifier = block.id;
    setIcon( icon, 'chevronUpDown' );
    setIcon( chevron, 'chevronRight' );
    toggle.append( icon, summary, status, chevron );
    detail.append( body );
    card.append( toggle, detail );

    return { element: card, toggle, summary, status, detail, body };
}

function updateCompaction( built, block, expanded )
{
    built.element.classList.toggle( 'open', expanded );
    built.element.classList.toggle( 'failed', block.phase === 'failed' );
    built.toggle.setAttribute( 'aria-expanded', expanded ? 'true' : 'false' );
    built.summary.textContent = compactionLine( block );
    built.status.textContent = block.phase === 'began' ? 'Running' : block.phase === 'failed' ? 'Failed' : '';
    built.detail.hidden = !expanded;
    built.body.textContent = compactionDetail( block );
}

/**
 * A call, as one quiet line in the reply (MilaAssistant.md 3.1): its summary in plain words, and opened, the tool's name,
 * arguments and result. Only a call waiting on the person's grant is drawn as a card, with its question.
 */
function createToolRecord( block )
{
    const card = element( 'div', 'tool-call' );
    const toggle = button( 'tool-toggle', null, 'toggle' );
    const icon = element( 'span', 'tool-icon' );
    const summary = element( 'span', 'tool-summary', block.summary );
    const name = element( 'div', 'tool-name', block.name );
    const status = element( 'span', 'tool-status' );
    const chevron = element( 'span', 'chevron' );
    const detail = element( 'div', 'tool-detail' );
    const argumentsLabel = element( 'div', 'tool-section-label', 'Arguments' );
    const argumentsBody = element( 'pre', 'tool-text' );
    const resultLabel = element( 'div', 'tool-section-label', 'Result' );
    const resultBody = element( 'pre', 'tool-text' );

    const approval = element( 'div', 'tool-approval' );
    const made = button( 'link tool-made', 'Open', 'open-made-file' );
    const offer = element( 'div', 'tool-offer' );
    const plan = element( 'div', 'tool-plan' );

    made.hidden = true;
    offer.hidden = true;
    plan.hidden = true;
    card.dataset.block = block.id;
    toggle.dataset.identifier = block.id;
    setIcon( icon, 'tool' );
    setIcon( chevron, 'chevronRight' );
    toggle.append( icon, summary, status, chevron );
    detail.append( name, argumentsLabel, argumentsBody, resultLabel, resultBody );
    card.append( toggle, plan, made, offer, detail, approval );

    return { element: card, toggle, summary, status, detail, argumentsBody, resultBody, approval, made, offer, plan, planKey: null,
        offerKey: null, choices: null };
}

const choiceLabels = {
    allow_once: 'Allow once',
    allow_conversation: 'Allow in this conversation',
    deny: 'Deny'
};

/** A word after the line only where the call did not simply run; a card waiting on the person needs none. */
function toolStatus( block )
{
    if ( block.choices !== null )
        return '';

    if ( block.decision === 'deny' && block.result !== null )
        return 'Declined';

    if ( block.notRun )
        return 'Not run';

    if ( block.result === null )
        return 'Running';

    return block.isError ? 'Failed' : '';
}

function toolResultText( block )
{
    if ( block.choices !== null )
        return 'Runs once you allow it.';

    if ( block.notRun )
        return 'Not run.';

    return block.result === null ? 'Waiting for the result.' : readableJson( block.result );
}

/**
 * A call waiting for the person is shown open, whatever its toggle says: its arguments are what is
 * being approved. A project proposed is shown as the project instead, so its arguments stay folded.
 */
function updateTool( built, block, expanded, busy )
{
    const waiting = block.choices !== null;
    const declined = block.decision === 'deny';
    const shownAsProject = block.name === 'make_project' && Boolean( block.proposed );
    const open = expanded || ( waiting && !shownAsProject );

    built.element.classList.toggle( 'open', open );
    built.element.classList.toggle( 'waiting', waiting );
    built.element.classList.toggle( 'failed', block.isError && !declined );
    built.toggle.setAttribute( 'aria-expanded', open ? 'true' : 'false' );
    built.status.textContent = toolStatus( block );

    // Where Mila went is the call's line once it has gone there (5.2): *Opened Calculator app*. A name Mila gave the
    // chat says it was Mila's (4.7).
    const line = block.went ? block.went.text : namedLine( block ) ?? block.summary;

    if ( built.summary.textContent !== line )
        built.summary.textContent = line;

    built.detail.hidden = !open;
    built.argumentsBody.textContent = readableArguments( block.arguments,
        block.name === 'write_file' && !waiting ? [ 'content' ] : [] );
    built.resultBody.textContent = toolResultText( block );
    updateMadeLink( built, block );
    updatePlan( built, block, busy );
    updateOffer( built, block );
    updateApproval( built, block );
}

/**
 * The steps a propose_plan call proposed, as they stand: the session's plan where this call's is the chat's current one,
 * otherwise the steps as proposed, one a line.
 */
function planSteps( block )
{
    if ( Array.isArray( block.plan ) )
        return block.plan;

    let text = '';

    try
    {
        const parsed = JSON.parse( block.arguments );
        text = typeof parsed.steps === 'string' ? parsed.steps : '';
    }
    catch
    {
        text = '';
    }

    return text.split( '\n' ).map( ( line ) => line.trim().replace( /^(\d+[.)]|[-*•])\s+/, '' ) ).filter( ( line ) => line.length > 0 )
        .map( ( line ) => ( { text: line, status: 'pending' } ) );
}

/**
 * A plan in the conversation where it was proposed (MilaAssistant.md 3.1): every step, marked as the model works; a
 * step spins only while the chat is working.
 */
function updatePlan( built, block, working )
{
    const steps = block.name === 'propose_plan' ? planSteps( block ) : [];
    const key = JSON.stringify( [ steps, Array.isArray( block.plan ), working ] );

    if ( built.planKey === key )
        return;

    built.planKey = key;
    clear( built.plan );
    built.plan.hidden = steps.length === 0;

    if ( steps.length === 0 )
        return;

    if ( Array.isArray( block.plan ) )
        built.plan.append( element( 'div', 'plan-progress', planProgress( block.plan ) ) );

    const list = element( 'ol', 'plan-steps' );

    for ( const step of steps )
    {
        const item = element( 'li', 'plan-step' );

        item.classList.add( step.status );
        item.append( stepMark( step.status, working ), element( 'span', 'plan-text', step.text ) );
        list.append( item );
    }

    built.plan.append( list );
}

/** A move Mila made (5.4, 6), as it stands; one a chat stored before 2026-11-28 left unanswered was never made. */
function moveLine( offer )
{
    switch ( offer.state )
    {
        case 'accepted': return 'Moved this chat into ' + offer.name;
        case 'undone': return 'Kept this chat separate from ' + offer.name;
        default: return 'Did not move this chat into ' + offer.name;
    }
}

/**
 * What Mila did by this call (5.4, 6), as the session keeps it: the project it made and the chats it gathered, or the
 * project it moved this chat into, and whether that was undone. A chat stored before 2026-11-28 may hold an offer never
 * taken, drawn as not made.
 */
function updateOffer( built, block )
{
    const offer = block.offer ?? null;
    const key = JSON.stringify( offer );

    if ( built.offerKey === key )
        return;

    built.offerKey = key;
    clear( built.offer );
    built.offer.hidden = offer === null;

    if ( offer === null )
        return;

    if ( offer.kind === 'move' )
    {
        built.offer.append( element( 'p', 'offer-text', moveLine( offer ) ) );

        return;
    }

    built.offer.append( element( 'div', 'offer-name', offer.name ) );

    if ( typeof offer.purpose === 'string' && offer.purpose.length > 0 )
        built.offer.append( element( 'div', 'offer-text', offer.purpose ) );

    // The chat that made the project moved into it (Todd, 2026-12-06); earlier chats it gathered are named. An offer made
    // between the morning and evening of that day left the chat where it was, and says nothing of it.
    if ( offer.moved === true )
        built.offer.append( element( 'div', 'offer-text', 'This chat moved into it.' ) );

    const gathered = gatheredLine( offer );

    if ( gathered !== null )
        built.offer.append( element( 'div', 'offer-text', gathered.replace( /^Gathers/, 'Gathered' ) ) );

    // Where the project's files go (AssistantProjects.md 2.1).
    if ( typeof offer.root === 'string' && offer.root.length > 0 )
    {
        const where = element( 'div', 'offer-text', 'Its folder: ' + offer.root );

        where.title = offer.root;
        built.offer.append( where );
    }

    // No link to the project this chat moved into, whose head already names it (Todd's walk, 2026-12-07).
    if ( offer.state === 'accepted' && typeof offer.project === 'string' )
    {
        if ( offer.moved !== true )
        {
            const open = button( 'link', 'Open ' + offer.name, 'offer-open-project' );
            open.dataset.project = offer.project;
            built.offer.append( open );
        }
    }
    else
    {
        built.offer.append( element( 'div', 'offer-state', offer.state === 'undone' ? 'Undone' : 'Not made' ) );
    }
}

/** A file a call wrote opens its drawer (4.9) once the reply is stored, which the turn's own class shows. */
function updateMadeLink( built, block )
{
    const writes = block.name === 'write_file' || block.name === 'edit_file';
    const wrote = writes && typeof block.result === 'string' && !block.isError && block.decision !== 'deny';
    let path = null;

    if ( wrote )
    {
        try
        {
            const parsed = JSON.parse( block.arguments );
            path = typeof parsed.path === 'string' ? parsed.path : null;
        }
        catch
        {
            path = null;
        }
    }

    built.made.hidden = path === null;

    if ( path !== null )
    {
        built.made.dataset.path = path;
        built.made.setAttribute( 'aria-label', 'Open ' + folderName( path ) );
    }
}

function updateApproval( built, block )
{
    built.approval.hidden = block.choices === null;

    if ( built.choices === block.choices )
        return;

    built.choices = block.choices;
    clear( built.approval );

    if ( block.choices === null )
        return;

    if ( block.name === 'request_folder' )
    {
        folderQuestion( built, block );

        return;
    }

    if ( Array.isArray( block.places ) && block.places.length > 0 )
    {
        placeQuestion( built, block );

        return;
    }

    if ( block.name === 'make_project' && block.proposed )
    {
        projectQuestion( built, block );

        return;
    }

    const words = approvalWords( block );

    if ( words.facts.length > 0 )
    {
        const sends = element( 'dl', 'tool-reaches tool-sends' );

        for ( const [ label, value ] of words.facts )
            sends.append( element( 'dt', null, label ), element( 'dd', null, value ) );

        built.approval.append( sends );
    }

    const reaches = reachesList( block.reaches );

    if ( reaches !== null )
        built.approval.append( reaches );

    for ( const note of words.notes )
        built.approval.append( element( 'p', 'tool-note', note ) );

    const question = element( 'span', 'tool-question', words.question );
    built.approval.append( question );

    for ( const choice of block.choices )
    {
        const style = choice === 'deny' ? 'chip-button quiet' : 'chip-button';
        const choiceButton = button( style, choiceLabels[ choice ], 'tool-decision' );
        choiceButton.dataset.turn = block.turnId;
        choiceButton.dataset.call = block.callId;
        choiceButton.dataset.decision = choice;
        built.approval.append( choiceButton );
    }
}

/**
 * A project Mila would make, put to the person in a chat that has read from outside (AssistantProjects.md 7.4, 10.1;
 * elsewhere the person's yes in words is enough): the project as it would be made and where its folder would be, in
 * place of the call's arguments.
 */
function projectQuestion( built, block )
{
    const proposed = block.proposed;
    const details = element( 'div', 'project-proposal' );

    details.append( element( 'div', 'offer-name', proposed.name ) );

    if ( typeof proposed.purpose === 'string' && proposed.purpose.length > 0 )
        details.append( element( 'div', 'offer-text', proposed.purpose ) );

    if ( typeof proposed.folder === 'string' && proposed.folder.length > 0 )
    {
        const where = element( 'div', 'offer-text', 'In ' + proposed.folder );

        where.title = proposed.folder;
        details.append( where );
    }

    built.approval.append( details );

    const start = button( 'chip-button', 'Make the project', 'tool-decision' );
    start.dataset.turn = block.turnId;
    start.dataset.call = block.callId;
    start.dataset.decision = 'allow_once';

    const decline = button( 'chip-button quiet', 'Not now', 'tool-decision' );
    decline.dataset.turn = block.turnId;
    decline.dataset.call = block.callId;
    decline.dataset.decision = 'deny';

    built.approval.append( start, decline );
}

/**
 * Mila asking for a folder (AssistantInterface.md 5.5): the call's line already says why, and the answer is the
 * picker, since the folder chosen is what the answer gives. In a project of several folders each is offered first,
 * with how far Mila may go in it (10); another from the picker is this chat's alone.
 */
function folderQuestion( built, block )
{
    const offered = Array.isArray( block.projectFolders ) ? block.projectFolders : [];
    const question = element( 'span', 'tool-question', 'Give this chat a folder?' );
    const choose = button( offered.length > 0 ? 'chip-button quiet' : 'chip-button', offered.length > 0 ? 'Another folder' : 'Choose a folder', 'choose-folder' );
    choose.dataset.turn = block.turnId;
    choose.dataset.call = block.callId;

    const decline = button( 'chip-button quiet', 'Not now', 'tool-decision' );
    decline.dataset.turn = block.turnId;
    decline.dataset.call = block.callId;
    decline.dataset.decision = 'deny';

    built.approval.append( question );

    for ( const folder of offered )
    {
        const pick = button( 'chip-button', folderName( folder.path ) + ( folder.access === 'read_write' ? ' (read and write)' : ' (read)' ), 'tool-decision' );
        pick.dataset.turn = block.turnId;
        pick.dataset.call = block.callId;
        pick.dataset.decision = 'allow_once';
        pick.dataset.folder = folder.path;
        pick.title = folder.path;
        built.approval.append( pick );
    }

    built.approval.append( choose, decline );
}

/**
 * Several places fit what Mila was asked to open, in a chat that has read from outside (AssistantInterface.md 5.2 and
 * 5.6): the person chooses, so their names never reach the model. Choosing none opens nothing.
 */
function placeQuestion( built, block )
{
    built.approval.append( element( 'span', 'tool-question', 'Which did you mean?' ) );

    for ( const place of block.places )
    {
        const pick = button( 'chip-button', place.name, 'tool-decision' );
        pick.dataset.turn = block.turnId;
        pick.dataset.call = block.callId;
        pick.dataset.decision = 'allow_once';
        pick.dataset.placeView = place.view;
        pick.dataset.placeId = place.id ?? '';
        pick.title = place.view === 'project' ? 'The project ' + place.name : 'The chat ' + place.name;
        built.approval.append( pick );
    }

    const none = button( 'chip-button quiet', 'None of these', 'tool-decision' );
    none.dataset.turn = block.turnId;
    none.dataset.call = block.callId;
    none.dataset.decision = 'deny';
    built.approval.append( none );
}

/**
 * What the call would reach if allowed, as the session says: its folders, the folders of the
 * programs it may run, and whether the internet. Nothing for a call that reaches none of them.
 */
function reachesList( reaches )
{
    if ( !reaches )
        return null;

    const rows = [];

    for ( const folder of reaches.folders )
        rows.push( [ folder.access === 'read_write' ? 'Reads and writes' : 'Reads', folder.path ] );

    // Many folders, so they are counted, and listed on opening, beside the command they serve.
    if ( reaches.program_folders.length > 0 )
    {
        const count = reaches.program_folders.length;
        const folders = element( 'details', 'tool-program-folders' );
        folders.append( element( 'summary', null, count === 1 ? '1 folder' : count + ' folders' ),
            element( 'div', null, reaches.program_folders.join( '\n' ) ) );
        rows.push( [ 'Runs programs from', folders ] );
    }

    if ( reaches.runs_programs || reaches.network )
        rows.push( [ 'Internet', reaches.network ? 'Yes' : 'No' ] );

    if ( rows.length === 0 )
        return null;

    const list = element( 'dl', 'tool-reaches' );

    for ( const [ label, value ] of rows )
    {
        const definition = element( 'dd', null, typeof value === 'string' ? value : null );

        if ( typeof value !== 'string' )
            definition.append( value );

        list.append( element( 'dt', null, label ), definition );
    }

    return list;
}

// ---- Copying ---------------------------------------------------------------------------------

function replyText( entry )
{
    if ( entry.answer !== null )
        return entry.answer;

    const answers = entry.blocks.filter( ( block ) => block.kind === 'answer' );
    const texts = answers.map( ( block ) => block.text );

    return texts.join( '\n\n' );
}

function copyCode( target )
{
    const block = target.closest( '.code-block' );
    const code = block === null ? null : block.querySelector( 'code' );

    if ( code === null )
        return;

    copyText( code.textContent, target );
}

function copyText( text, target )
{
    const confirm = () => showCopied( target );
    const ignore = () => null;
    const written = navigator.clipboard.writeText( text );

    written.then( confirm, ignore );
}

function showCopied( target )
{
    const restore = () => markCopied( target, false );

    markCopied( target, true );
    window.setTimeout( restore, 1200 );
}

function markCopied( target, copied )
{
    target.classList.toggle( 'copied', copied );

    if ( target.dataset.action === 'copy-code' )
    {
        target.textContent = copied ? 'Copied' : 'Copy';

        return;
    }

    setIcon( target, copied ? 'check' : 'copy' );
}
