// The conversation: user turns, assistant turns built from their blocks in order of occurrence,
// and the session's quiet lines. An entry or a block is rebuilt only when the reducer gave it a
// new object, so a streamed token touches one element.

import { attachmentName, element, button, iconButton, setIcon, clear, stepMark, planList } from '../dom.js';
import { appendPiece } from './message-text.js';
import { renderMarkdown } from '../markdown.js';
import { summarizeTurn, isBusy, emptyScreen, setupPane, planRunSections, isPlanCall, isSuggestion, chatWindowRunOf } from '../state.js';
import { resultView } from './call-results.js';
import { suggestedParts } from './place-parts.js';
import { thoughtLabel, statsLine, finishNotice, readableArguments, namedLine, formatBytes, modelTitle, approvalWords, folderName, planProgress,
    gatheredLine, compactionLine, compactionDetail, failureLine } from '../format.js';

const stickDistance = 80;

/** The program a run_program call names, or null. */
function programPathOf( block )
{
    if ( block?.kind !== 'tool' || block.name !== 'run_program' )
        return null;

    try
    {
        const path = JSON.parse( block.arguments ).path;

        return typeof path === 'string' ? path : null;
    }
    catch
    {
        return null;
    }
}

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

        // A program a chat opened ends from its call's line, since the reply no longer waits for it.
        if ( action === 'program-end' )
            actions.send( { type: 'program.end', run: Number( target.dataset.run ) } );

        if ( action === 'tool-decision' )
        {
            const place = target.dataset.placeView === undefined ? undefined
                : { view: target.dataset.placeView, id: target.dataset.placeId === '' ? null : target.dataset.placeId };

            actions.decideTool( target.dataset.turn, target.dataset.call, target.dataset.decision, target.dataset.folder, place );
        }

        if ( action === 'choose-folder' )
            actions.chooseFolder( target.dataset.turn, target.dataset.call );

        if ( action === 'instructions-use' || action === 'instructions-decline' )
            actions.send( { type: 'instructions.decide', project: target.dataset.project, id: target.dataset.suggestion,
                decision: action === 'instructions-use' ? 'use' : 'decline' } );

        if ( action === 'offer-focus-project' )
            actions.focusProject( target.dataset.project );

        if ( action === 'load-model' )
        {
            const message = { type: 'model.load', name: target.dataset.name, quantization: null };
            actions.send( message );
        }

        if ( action === 'open-about-you' )
            actions.openSettings( 'you' );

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

    /**
     * End on the latest run_program call of each program still open beside Mila (Apps/Assistant/AssistantWindowPrograms.md 3),
     * named for the program it ends; hidden on every other.
     */
    function markWindowRuns( state )
    {
        const latest = new Map();

        for ( const record of records.values() )
        {
            for ( const built of record.blocks?.values() ?? [] )
            {
                if ( built.end === undefined )
                    continue;

                built.end.hidden = true;
                const path = programPathOf( built.block );

                if ( path !== null )
                    latest.set( path, built );
            }
        }

        for ( const [ path, built ] of latest )
        {
            const going = chatWindowRunOf( state, state.conversationId, path );

            if ( going === undefined )
                continue;

            built.end.hidden = false;
            built.end.dataset.run = String( going.run );
            built.end.textContent = 'End ' + going.name;
        }
    }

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

        // The plan a reply works through: the latest made before it or in it, whose steps name its sections. A chat that
        // took up the project's plan from another made none, and its sections are named by that one.
        const taken = state.projects.find( ( project ) => project.plan?.conversation === state.conversationId )?.plan ?? null;
        let plan = taken === null ? null : taken.steps;
        const busy = state.transcript.some( ( entry ) => entry.kind === 'assistant' && entry.streaming );

        for ( const entry of state.transcript )
        {
            seen.add( entry.id );

            if ( entry.kind === 'assistant' )
            {
                const proposed = entry.blocks.filter( ( block ) => block.kind === 'tool' && isPlanCall( block.name ) && !block.isError ).pop();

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
        markWindowRuns( state );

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
    // The app's line before a reply Mila began on its own, never drawn as the person's words.
    if ( entry.app === true )
        return element( 'p', 'app-line', entry.text );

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

    if ( entry.text.length === 0 )
        return turn;

    const bubble = element( 'div', 'user-bubble' );

    for ( const piece of entry.pieces ?? [ { source: 'typed', text: entry.text } ] )
        appendPiece( bubble, piece );

    turn.append( bubble );

    return turn;
}

function buildAttachmentReference( attachment )
{
    const chip = element( 'span', 'attachment-reference' );
    const icon = element( 'span', 'attachment-icon' );
    const name = element( 'span', 'attachment-name', attachmentName( attachment ) );

    setIcon( icon, attachment.kind === 'audio' ? 'audio' : 'image' );
    chip.append( icon, name );

    if ( attachment.previewUrl === undefined || attachment.previewUrl === null )
        return chip;

    const picture = element( 'img', 'attachment-picture' );

    picture.alt = attachmentName( attachment );
    picture.title = attachmentName( attachment );
    picture.addEventListener( 'error', () =>
    {
        name.textContent = attachmentName( attachment ) + ' is missing';
        picture.replaceWith( chip );
    } );
    picture.src = attachment.previewUrl;

    return picture;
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
    const folded = foldedTries( entry.blocks );
    const thoughts = foldedThoughts( entry.blocks, folded.hidden );

    // A try that failed and was tried again is drawn as the last try's count, not a line of its own (2026-12-12:
    // "Not sure why the user has to see the same failure 3 times"); the thinking that led to a step is in its detail.
    // A call the app placed before the reply began -- the project's notes, records and app -- is what Mila knows from the
    // start, not its work (2026-12-13: Mila need not find the project's data source).
    const drawn = ( block ) =>
    {
        if ( folded.hidden.has( block.id ) || thoughts.hidden.has( block.id ) || block.placed === true )
            return null;

        const live = entry.streaming && indexOf.get( block.id ) === lastIndex;

        return renderBlock( record, block, live, surface.expanded.has( block.id ), busy, folded.earlier.get( block.id ) ?? [],
            thoughts.before.get( block.id ) ?? [] ).element;
    };

    // Before the first token, and after a call's result, the model is reading what it will answer.
    const last = entry.blocks.length > 0 ? entry.blocks[ entry.blocks.length - 1 ] : null;
    const reading = last === null || ( last.kind === 'tool' && last.result !== null );

    if ( entry.streaming && reading && record.readingLine === undefined )
        record.readingLine = readingLine();

    // A plan's run, one section a step (MilaAssistant.md 3.1): the step under way open while the reply runs, the others
    // folded, each opened or folded by the person from its line.
    const items = planRunSections( entry.id, entry.blocks, plan );
    const lastItem = items.findLast( ( item ) => item.kind !== 'block' || !isSuggestion( item.block ) ) ?? null;

    // A reply that ended with no words asked nothing, so a step it left in progress stopped there: drawn as failed,
    // never as the step under way, whatever a plan stored before the session closed such steps holds
    // (2026-12-19: the ring's state was still wrong).
    const silent = !entry.streaming && entry.app !== true && ( entry.answer ?? '' ).trim() === '';

    for ( const section of items )
    {
        if ( section.kind === 'block' )
        {
            const shown = drawn( section.block );

            if ( shown !== null )
                children.push( shown );

            continue;
        }

        const item = silent && section.status === 'in_progress' ? { ...section, status: 'failed' } : section;
        const working = entry.streaming && section === lastItem;
        const open = working !== surface.expanded.has( item.id );
        const built = record.steps.get( item.id ) ?? createStepRecord( item );
        const inside = item.blocks.map( drawn ).filter( ( shown ) => shown !== null );

        // The model reads in the step it is working in.
        if ( working && entry.streaming && reading )
            inside.push( record.readingLine );

        updateStep( built, item, open, working, stepFailure( item ) );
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

    // A reply with no words said nothing of what happened, so it says it stopped.
    const notice = entry.streaming ? null : finishNotice( entry.finish, silent );
    record.notice.textContent = notice === null ? '' : notice;
    record.notice.hidden = notice === null;
    record.notice.classList.toggle( 'cancelled', entry.finish === 'cancelled' );

    // The app's line where words answered an offer is no reply to copy or keep.
    record.footer.hidden = entry.streaming || entry.app === true;

    const summary = summarizeTurn( entry );
    record.stats.textContent = statsLine( summary );
}

/**
 * The calls folded into a later try at the same tool: a call that failed, followed by another of the same tool with only
 * Mila's thoughts between, is `hidden`, and the last of such a run is drawn with its count in `tries` and the tries
 * before it, in order, in `earlier`, so each one's outcome stays a click away (2026-12-13: the failed writes
 * showed nothing of what was tried).
 */
export function foldedTries( blocks )
{
    const hidden = new Set();
    const tries = new Map();
    const earlier = new Map();
    let previous = null;

    for ( const block of blocks )
    {
        if ( block.kind === 'thought' )
            continue;

        if ( block.kind !== 'tool' || block.placed === true )
        {
            previous = null;
            continue;
        }

        if ( previous !== null && previous.name === block.name && previous.isError && previous.choices === null )
        {
            hidden.add( previous.id );
            tries.set( block.id, ( tries.get( previous.id ) ?? 1 ) + 1 );
            earlier.set( block.id, [ ...( earlier.get( previous.id ) ?? [] ), previous ] );
        }

        previous = block;
    }

    return { hidden, tries, earlier };
}

/**
 * Mila's thoughts folded into the step they led to: a run of thoughts followed by a call is `hidden` and kept in
 * `before` under the call drawn for it, a try folded away passing its thoughts on to the try that is drawn. Thoughts
 * before Mila's words, or still being written, stay lines of their own (2026-12-12: fold the thought lines).
 */
export function foldedThoughts( blocks, triesHidden = new Set() )
{
    const hidden = new Set();
    const before = new Map();
    let pending = [];

    for ( const block of blocks )
    {
        if ( block.kind === 'thought' )
        {
            pending.push( block );
            continue;
        }

        if ( block.kind !== 'tool' )
        {
            pending = [];
            continue;
        }

        for ( const thought of pending )
            hidden.add( thought.id );

        if ( triesHidden.has( block.id ) )
            continue;

        if ( pending.length > 0 )
            before.set( block.id, pending );

        pending = [];
    }

    return { hidden, before };
}

function renderBlock( record, block, live, expanded, busy, earlier = [], thoughts = [] )
{
    const existing = record.blocks.get( block.id );
    const thinking = thoughts.map( ( thought ) => thought.text ).join( '\n\n' );
    const tries = earlier.length + 1;

    if ( existing !== undefined && existing.block === block && existing.live === live && existing.expanded === expanded && existing.busy === busy
        && existing.tries === tries && existing.thinking === thinking )
        return existing;

    const built = existing !== undefined ? existing : createBlockRecord( block );
    built.block = block;
    built.live = live;
    built.expanded = expanded;
    built.busy = busy;
    built.tries = tries;
    built.earlier = earlier;
    built.thinking = thinking;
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

/**
 * The ring and "Working": the model taking in the message, or a call's result, before it writes. It said "Reading",
 * the engine's word for it, which told the person nothing (2026-12-12: *Reading*).
 */
function readingLine()
{
    const line = element( 'div', 'reading' );
    const ring = element( 'span', 'caret' );

    ring.setAttribute( 'aria-hidden', 'true' );
    line.append( ring, element( 'span', 'reading-label', 'Working' ) );

    return line;
}

// ---- A plan's steps, as the reply works through them ------------------------------------------

/**
 * What a failed step failed at, on its line, so the person sees why without opening it (2026-12-19: failed
 * work gave the person no sign of it): the last call in it that failed and was not declined. Empty otherwise.
 */
function stepFailure( item )
{
    if ( item.status !== 'failed' )
        return '';

    const failed = item.blocks.filter( ( block ) => block.kind === 'tool' && block.isError && block.decision !== 'deny' ).pop();

    return failed === undefined ? '' : failureLine( failed );
}

/** One step of a plan's run: a quiet line with its mark and its words, opening to what was done in it. */
function createStepRecord( item )
{
    const container = element( 'div', 'plan-run-step' );
    const toggle = button( 'plan-run-toggle', null, 'toggle' );
    const chevron = element( 'span', 'chevron' );
    const mark = stepMark( item.status, false );
    const label = element( 'span', 'plan-run-text' );
    const reason = element( 'span', 'plan-run-reason' );
    const body = element( 'div', 'plan-run-body' );

    container.dataset.step = item.id;
    toggle.dataset.identifier = item.id;
    setIcon( chevron, 'chevronRight' );
    reason.hidden = true;
    toggle.append( chevron, mark, label, reason );
    container.append( toggle, body );

    return { element: container, toggle, mark, label, reason, body, key: null };
}

function updateStep( built, item, open, working, reason )
{
    built.element.classList.toggle( 'open', open );
    built.body.hidden = !open;
    built.toggle.setAttribute( 'aria-expanded', open ? 'true' : 'false' );

    const key = JSON.stringify( [ item.status, item.text, working, reason ] );

    if ( built.key === key )
        return;

    built.key = key;
    built.element.classList.remove( 'done', 'skipped', 'in_progress', 'failed' );
    built.element.classList.add( item.status );
    built.element.classList.toggle( 'working', working );

    const mark = stepMark( item.status, working );
    built.mark.replaceWith( mark );
    built.mark = mark;
    built.label.textContent = item.text;
    built.reason.textContent = reason;
    built.reason.hidden = reason === '';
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
 * A call, as one quiet line in the reply (MilaAssistant.md 3.1): its summary in plain words, and opened, the thinking that
 * led to it and what it found in a line, with many things found a click deeper (call-results.js). Only a call waiting on
 * the person's grant is drawn as a card, with its question and what it would do.
 */
function createToolRecord( block )
{
    const card = element( 'div', 'tool-call' );
    const toggle = button( 'tool-toggle', null, 'toggle' );
    const icon = element( 'span', 'tool-icon' );
    const summary = element( 'span', 'tool-summary', block.summary );
    const status = element( 'span', 'tool-status' );
    const chevron = element( 'span', 'chevron' );
    const detail = element( 'div', 'tool-detail' );
    const argumentsBody = element( 'pre', 'tool-text' );
    const resultBody = element( 'p', 'tool-result' );
    const items = element( 'details', 'tool-items' );
    const itemsLabel = element( 'summary', 'tool-items-label' );
    const itemsList = element( 'ol', 'tool-item-list' );
    const thinkingLabel = element( 'div', 'tool-section-label', 'Thinking' );
    const thinkingBody = element( 'div', 'tool-thinking markdown' );

    items.append( itemsLabel, itemsList );

    const approval = element( 'div', 'tool-approval' );
    const made = button( 'link tool-made', 'Open', 'open-made-file' );

    // What Mila would remember of the person, waiting for them to keep it (AssistantPersonRecord.md 3.1).
    const remembers = block.name === 'remember_about_user' || block.name === 'remember_name' ? button( 'link tool-made', 'Keep or remove it', 'open-about-you' ) : undefined;

    // A program run_program opened, ended from here while it stays open beside Mila (markWindowRuns).
    const end = block.name === 'run_program' ? button( 'setup-button tool-end', 'End', 'program-end' ) : undefined;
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
    detail.append( thinkingLabel, thinkingBody, argumentsBody, resultBody, items );
    card.append( toggle, plan, made, offer, detail, approval );

    if ( end !== undefined )
    {
        end.hidden = true;
        card.insertBefore( end, plan );
    }

    if ( remembers !== undefined )
    {
        remembers.hidden = true;
        card.insertBefore( remembers, plan );
    }

    return { element: card, toggle, summary, status, detail, argumentsBody, resultBody, items, itemsLabel, itemsList, itemsKey: null,
        thinkingLabel, thinkingBody, approval, made, offer, plan, planKey: null, offerKey: null, choices: null, end, remembers };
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

    if ( block.isError )
        return 'Failed';

    return waitsForPerson( block ) || ( isSuggestion( block ) && block.offer.state === 'waiting' ) ? 'Waiting for you' : '';
}

/** Whether what a call would remember of the person waits for them, as the session's answer to it says. */
function waitsForPerson( block )
{
    return ( block.name === 'remember_about_user' || block.name === 'remember_name' ) && typeof block.result === 'string'
        && /^(This|The name) waits for the user/.test( block.result );
}

export { failureText } from './call-results.js';

/** The many things a call found, a click deeper, drawn again only when they change. */
function updateItems( built, view )
{
    const key = JSON.stringify( [ view.itemsLabel, view.items ] );

    if ( built.itemsKey === key )
        return;

    built.itemsKey = key;
    built.items.hidden = view.items.length === 0;
    built.itemsLabel.textContent = view.itemsLabel;
    clear( built.itemsList );

    for ( const item of view.items )
        built.itemsList.append( element( 'li', 'tool-item', item ) );
}

/** The line a call is drawn as: the app named once Mila gives it a name. */
function callLine( block )
{
    if ( block.went )
        return block.went.text;

    const named = namedLine( block );

    if ( named !== null )
        return named;

    if ( block.name === 'write_app' )
    {
        try
        {
            const name = JSON.parse( block.arguments ).name;

            if ( typeof name === 'string' && name.trim() !== '' )
                return 'Writing the app ' + name.trim();
        }
        catch
        {
            // Arguments still being written, or not JSON: the summary stands.
        }
    }

    if ( isSuggestion( block ) )
        return 'Suggesting instructions for ' + block.offer.name;

    return block.summary;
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

    const tries = built.tries ?? 1;
    const status = toolStatus( block );

    built.status.textContent = tries > 1 ? ( status === '' ? '' : status + ' · ' ) + tries + ' tries' : status;

    // Where Mila went is the call's line once it has gone there (5.2): *Opened Calculator app*. A name Mila gave the
    // chat says it was Mila's (4.7).
    const line = callLine( block );

    if ( built.summary.textContent !== line )
        built.summary.textContent = line;

    built.detail.hidden = !open;

    if ( built.remembers !== undefined )
        built.remembers.hidden = !waitsForPerson( block );

    // What a call would do is shown only while the person is asked to allow it: that is what they allow. Otherwise the
    // call is what it found.
    const asking = waiting && !shownAsProject;

    built.argumentsBody.hidden = !asking;

    // An app's own text is not the card's to show: the app shows (2026-12-12: not the whole app
    // in the card).
    if ( asking )
        built.argumentsBody.textContent = readableArguments( block.arguments, block.name === 'write_app' ? [ 'html', 'edits' ] : [] );

    const view = resultView( block, built.earlier ?? [] );

    built.resultBody.textContent = view.line;
    built.resultBody.hidden = asking || view.line === '';
    updateItems( built, asking ? { items: [], itemsLabel: '' } : view );

    const thinking = built.thinking ?? '';

    built.thinkingLabel.hidden = thinking === '';
    built.thinkingBody.hidden = thinking === '';

    if ( open && thinking !== '' )
        built.thinkingBody.innerHTML = renderMarkdown( thinking );
    updateMadeLink( built, block );
    updatePlan( built, block, busy );
    updateOffer( built, block );
    updateApproval( built, block );
}

/**
 * The steps a make_plan call made, as they stand: the session's plan where this call's is the chat's current one,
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
    const steps = isPlanCall( block.name ) ? planSteps( block ) : [];
    const listed = built.expanded === true;
    const key = JSON.stringify( [ steps, Array.isArray( block.plan ), working, listed ] );

    if ( built.planKey === key )
        return;

    built.planKey = key;
    clear( built.plan );
    built.plan.hidden = steps.length === 0;

    if ( steps.length === 0 )
        return;

    if ( Array.isArray( block.plan ) )
        built.plan.append( element( 'div', 'plan-progress', planProgress( block.plan ) ) );

    // The steps are the reply's sections as it works through them, so here they are listed only when the person opens
    // the plan's line: listed here as well, each step showed twice (2026-12-13).
    if ( !listed )
        return;

    built.plan.append( planList( steps, working ) );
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

/** The instructions a change_project call suggests, from its arguments: the record kept on it holds none of their words. */
function suggestedWords( block )
{
    try
    {
        const words = JSON.parse( block.arguments )?.instructions;

        return typeof words === 'string' ? words.trim() : '';
    }
    catch
    {
        return '';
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

    // Instructions Mila suggested, which are in force only once the person uses them.
    if ( offer.kind === 'instructions' )
    {
        if ( offer.state === 'waiting' )
            built.offer.append( ...suggestedParts( { id: offer.project, suggested_instructions: { id: offer.id, instructions: suggestedWords( block ) } } ) );
        else
            built.offer.append( element( 'div', 'offer-state', offer.state === 'used' ? 'You use these instructions for ' + offer.name
                : offer.state === 'declined' ? 'Declined' : 'Not used' ) );

        return;
    }

    built.offer.append( element( 'div', 'offer-name', offer.name ) );

    if ( typeof offer.purpose === 'string' && offer.purpose.length > 0 )
        built.offer.append( element( 'div', 'offer-text', offer.purpose ) );

    // The chat that made the project moved into it; earlier chats it gathered are named. An offer made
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

    // No link to the project this chat moved into, whose head already names it (walk, 2026-12-07).
    if ( offer.state === 'accepted' && typeof offer.project === 'string' )
    {
        if ( offer.moved !== true )
        {
            // Its name brings it into focus; nothing opens a project.
            const focus = button( 'link', offer.name, 'offer-focus-project' );
            focus.dataset.project = offer.project;
            built.offer.append( focus );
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
