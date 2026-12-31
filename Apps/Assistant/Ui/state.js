// The page's state, reduced from the messages of MilaAssistant.md section 4 in both directions.
// No DOM access, so the page's behaviour is testable under node --test. Every change returns new
// objects along the changed path and keeps the rest, so the view can compare by identity.

const logLimit = 2000;

export function createInitialState()
{
    return {
        connected: false,
        session: null,
        conversations: [],
        conversationId: null,
        // The chat asked for and not yet loaded: until it is, conversationId is still the one before it.
        opening: null,
        // An earlier chat, shown to be read (AssistantMasterSession.md 7): `{activeId, held, project, folder, ended}`, `held`
        // the current chat's transcript, which a reply's messages go on writing; null otherwise.
        viewing: null,
        // The workspace's projects and events (AssistantInterface.md phase 4), and the project in focus.
        projects: [],
        events: [],
        eventsBefore: null,
        eventsPaging: false,
        projectId: null,
        transcript: [],
        installedModels: [],
        modelsKnown: false,
        publishedModels: null,
        suggestedModel: null,
        // The onboarding model the session picked for this computer (AssistantOnboarding.md 4.4), once it is listed.
        onboardingModel: null,
        publishedRequested: false,
        license: null,
        licenseError: null,
        licenseRead: false,
        setupStep: 'welcome',
        setupInstalling: false,
        // The model an install was asked for, until the session reports on it: its card shows the bar from the press.
        installAsked: null,
        progress: null,
        restore: null,
        modelsError: null,
        attachments: [],
        logs: [],
        nextEntryNumber: 1,
        // Where the person is (AssistantInterface.md 4): the workspace, all projects, a project, all chats, activity,
        // what Mila can reach, or the open chat.
        place: 'workspace',
        // The session's conversation was begun from the Mila bar, so the bar goes on with it away from the chat.
        barOwned: true,
        // The conversation risen over the place in the main area, as it does when the person sends or Mila replies, until
        // they fold it back to the place (AssistantMasterSession.md 7).
        raised: false,
        // The chat whose reply ended while the person was away from it, until they go back to it (2026-12-13: a
        // chat left while busy can finish).
        replied: null,
        about: null,
        // The *Made* drawer (4.9): what was asked for, the session's answer, and why there is none.
        creation: null,
        // A chat Mila opened by asking (5.2), which opens once the reply that opened it ends.
        wentToChat: null,
        // The sidebar's *New project* asked Mila for one (4.1), so the bar says what to tell it until something is sent.
        askingForProject: false,
        // The Project Explorer's folders as the session listed them, for one root at a time (AssistantProjects.md 4).
        tree: null,
        // The programs a project's build made, as the session listed them for the explorer's *Programs*
        // (AssistantProjects.md 4.6): `{key, items}`, `items` each `{path, name, built}`.
        programs: null,
        // The programs with a window running beside Mila, each `{run, project, path, name}`: a project's program shows
        // End on its row while it runs (Apps/Assistant/AssistantWindowPrograms.md 5).
        windowRuns: [],
        // The person's own git status of the root shown, for the explorer's status column (AssistantProjects.md 4.1):
        // `{key, repository, files}`, `files` each relative path in lower case to `modified` or `new`.
        gitStatus: null,
        // The project the Workspace Explorer selected, previewed in the pane without the person going into it
        // (AssistantWorkspaceNodes.md 5.1).
        previewId: null,
        // Each project's app as the session gave it (AssistantProjectApps.md 4.1), by the project's id: `asked` until
        // the session answers, null for a project with none, else `{name, html}`.
        apps: {},
        // A project with an app opens on it, the person working in it; false while they look at its page instead.
        appShown: true,
        // What each project's app last told Mila the person sees, `{text, structured}`, by project id
        // (AssistantProjectApps.md 4.7): given back to the app when it opens again, and to Mila with the next message.
        appViews: {},
        appFailures: {}
    };
}

export const places = [ 'workspace', 'projects', 'project', 'preview', 'chats', 'activity', 'reach', 'chat' ];

export function reduce( state, message )
{
    return settleReplied( state, reduceMessage( state, message ), message );
}

function reduceMessage( state, message )
{
    // A reply's messages are the active chat's, kept aside while another chat is shown (4.7).
    if ( state.viewing !== null && typeof message.type === 'string' && message.type.startsWith( 'turn.' ) )
        return reduceInActiveChat( state, message );

    switch ( message.type )
    {
        case 'session.state':
            return reduceSessionState( state, message );

        case 'models.list':
            return {
                ...state,
                installedModels: message.installed,
                modelsKnown: true,
                publishedModels: message.published,
                suggestedModel: message.suggested ?? null,
                onboardingModel: message.onboarding ?? null,
                publishedRequested: false
            };

        case 'progress':
            // The model's memory coming back is the transcript's to show, not Settings'.
            if ( message.task === 'restore' )
                return { ...state, restore: message.done < message.total ? message : null };

            return { ...state, progress: message, installAsked: null };

        // An unnamed chat is a new chat wherever it is, one stored as a project's *New session* included
        // (2026-12-13: a chat is a chat, wherever it is).
        case 'conversations.list':
            return syncOffers( { ...state, conversations: message.items.map( ( item ) => ( item.named === false && item.title !== 'New chat'
                ? { ...item, title: 'New chat' } : item ) ) } );

        case 'projects.list':
            return planInTranscript( reduceProjectsList( state, message ) );

        case 'activity.list':
            return reduceActivityList( state, message );

        // A project just made, by the person or by Mila on their yes, comes into focus.
        case 'project.made':
            return { ...state, place: 'project', projectId: message.id };

        case 'conversation.loaded':
            return message.view === true ? reduceConversationViewed( { ...state, opening: null }, message )
                : planInTranscript( reduceConversationLoaded( { ...state, opening: null, viewing: null }, message ) );

        // The page's alone: what is shown is what the bar goes on with, the active chat's reply having ended (4.7).
        case 'view.end':
            return { ...state, viewing: null };

        // The page's alone: back to the active chat from one viewed, as the reply left it (4.7).
        // Back to the current chat, in its context.
        case 'conversation.return':
        {
            const activeId = state.viewing === null ? state.conversationId : state.viewing.activeId;
            const where = chatPlace( state, state.conversations.find( ( item ) => item.id === activeId ) );

            return state.viewing === null ? { ...state, ...where } : planInTranscript( { ...state, ...where,
                opening: null, conversationId: state.viewing.activeId, transcript: state.viewing.held, viewing: null } );
        }

        case 'creation.loaded':
            return state.creation === null ? state : { ...state, creation: { ...state.creation, loaded: message, problem: null } };

        case 'project.tree_listed':
            return reduceTreeListed( state, message );

        case 'app.loaded':
            return reduceAppLoaded( state, message );

        case 'project.tree_changed':
            return reduceTreeChanged( state, message );

        case 'project.git_status_listed':
            return reduceGitStatusListed( state, message );

        case 'project.programs_listed':
            return treeKey( message ) === null ? state : { ...state, programs: { key: treeKey( message ),
                items: Array.isArray( message.programs ) ? message.programs.filter( ( program ) => typeof program?.path === 'string' ) : [] } };

        case 'program.window_opened':
            return Number.isInteger( message.run ) && typeof message.name === 'string'
                ? { ...state, windowRuns: [ ...state.windowRuns.filter( ( going ) => going.run !== message.run ),
                    { run: message.run, project: String( message.project ?? '' ), chat: String( message.chat ?? '' ),
                        path: String( message.path ?? '' ), name: message.name } ] }
                : state;

        case 'program.window_closed':
            return state.windowRuns.some( ( going ) => going.run === message.run )
                ? { ...state, windowRuns: state.windowRuns.filter( ( going ) => going.run !== message.run ) }
                : state;

        case 'project.file_done':
            return reduceFileDone( state, message );

        // A reply Mila begins on its own follows the app's line, such as a program closing (AssistantWindowPrograms.md 3).
        case 'turn.app_line':
            return message.conversation_id === state.conversationId && typeof message.text === 'string'
                ? appendEntry( state, { kind: 'user', app: true, text: message.text, attachments: [] } ) : state;

        case 'turn.begin':
            return reduceTurnBegin( state, message );

        // The interview's chat is open: the setup ends and the workspace opens on it (AssistantOnboarding.md 4.4).
        case 'interview':
            return { ...state, place: 'chat', barOwned: false, setupStep: 'done' };

        case 'turn.text':
            return updateTurn( state, message.turn_id, reduceTurnText, message );

        case 'turn.thought_break':
            return updateTurn( state, message.turn_id, reduceThoughtBreak, message );

        case 'turn.tool_call':
            return updateTurn( state, message.turn_id, reduceToolCall, message );

        case 'turn.tool_approval':
            return updateTurn( state, message.turn_id, reduceToolApproval, message );

        case 'turn.tool_result':
            return planInTranscript( updateTurn( state, message.turn_id, reduceToolResult, message ) );

        case 'turn.went':
            return reduceTurnWent( state, message );

        case 'turn.offer':
            return updateTurn( state, message.turn_id, ( turn ) => updateToolBlock( turn, message.call_id, { offer: message.offer } ), message );

        case 'turn.round_end':
            return updateTurn( state, message.turn_id, reduceRoundEnd, message );

        // Compaction is part of the turn, in its place among the rounds, as a call is.
        case 'turn.compaction':
            return updateTurn( state, message.turn_id, reduceCompaction, message );

        case 'turn.end':
            return updateTurn( state, message.turn_id, reduceTurnEnd, message );

        case 'attachment.accepted':
            return reduceAttachmentAccepted( state, message );

        case 'attachment.refused':
            return reduceAttachmentRefused( state, message );

        case 'info':
            return reduceInfo( state, message );

        case 'error':
            return reduceError( state, message );

        case 'log':
            return reduceLog( state, message );

        // The page's own requests: those that change what the page shows before any reply.

        case 'ready':
            return { ...state, connected: true };

        case 'app.open':
            return typeof message.project === 'string' ? { ...state, apps: { ...state.apps, [ message.project ]: 'asked' } } : state;

        case 'app.show':
            return { ...state, appShown: true };

        case 'app.hide':
            return { ...state, appShown: false };

        // The app could not be drawn: a fact the window saw, so it waits on the person until a new version loads (MilaVision 9.3's first step: a stuck signal the app sees, with no model).
        // `whole` when the app drew nothing at all, which the window then stands in for; a failure is never made smaller.
        case 'app.failed':
            return typeof message.project !== 'string' ? state : { ...state, appFailures: { ...state.appFailures,
                [ message.project ]: message.whole === true || state.appFailures?.[ message.project ] === 'whole' ? 'whole' : 'part' } };

        case 'app.viewed':
            return typeof message.project !== 'string' ? state
                : { ...state, appViews: { ...state.appViews, [ message.project ]: { text: String( message.text ?? '' ), structured: message.structured ?? null } } };

        // Written anywhere, it rises over the place (AssistantMasterSession.md 7). A chat has one context, so written in
        // another than the current chat's, a new chat begins there and shows alone.
        case 'turn.send':
        {
            const begun = writtenElsewhere( state, message ) ? { ...state, conversationId: null, transcript: [] } : state;

            return { ...reduceTurnSend( begun, message ), askingForProject: false, barOwned: state.place !== 'chat' || state.barOwned,
                raised: true };
        }

        // The page's alone: the conversation folds back to the place, or rises over it again.
        case 'conversation.fold':
            return state.raised ? { ...state, raised: false } : state;

        case 'conversation.raise':
            return { ...state, raised: true, barOwned: true };

        case 'turn.tool_decision':
            return updateTurn( state, message.turn_id, reduceToolDecision, message );

        // Every new conversation is the bar's, at home where it is begun. While another chat's reply is under way, the
        // active chat's transcript stays held for it (4.7).
        case 'conversation.new':
            return { ...state, conversationId: null, transcript: [], attachments: [], barOwned: true, raised: false,
                askingForProject: false, viewing: state.viewing === null ? null : { ...state.viewing, project: null, folder: null, ended: false } };

        // A chat opens in its context: a project's over that project, which stays in focus; the Workspace's with the pane
        // to itself.
        case 'conversation.open':
        case 'conversation.view':
        {
            const home = chatContext( state, state.conversations.find( ( item ) => item.id === message.id ) );
            const where = home === null ? { place: 'chat', barOwned: false } : { place: 'project', projectId: home, barOwned: true, raised: true };

            return { ...state, ...where, askingForProject: false, creation: null,
                opening: typeof message.id === 'string' && message.id !== state.conversationId ? message.id : null };
        }

        // The page's alone, never sent: the sidebar's *New project* asked Mila for one, in the new chat it began.
        case 'project.ask':
            return { ...state, askingForProject: true };

        case 'conversation.delete':
            return reduceConversationDelete( state, message );

        case 'project.delete':
            return state.projectId === message.id ? { ...state, place: state.place === 'project' ? 'projects' : state.place, projectId: null } : state;

        case 'activity.open':
            return { ...state, eventsPaging: message.before !== null && message.before !== undefined };

        case 'creation.open':
        case 'project.file_open':
            return { ...state, creation: { request: message, loaded: null, problem: null } };

        // A change the person asks for in the explorer clears what the last one said.
        case 'project.file_action':
            return state.tree === null ? state : { ...state, tree: { ...state.tree, done: null } };

        // The page's alone: the file over the place closed.
        case 'creation.close':
            return { ...state, creation: null };

        // The page's alone: the chat Mila opened has been asked for, now that the reply that opened it has ended.
        case 'went.chat_opened':
            return { ...state, wentToChat: null };

        // The page's alone, never sent: where the person goes, which changes nothing of the conversation
        // (2026-12-13: opening a project does not switch the conversation). Going somewhere leaves a file open over the
        // place (walk 24, 2026-11-30).
        case 'place.open':
        {
            const opened = reducePlaceOpen( state, message );

            if ( opened === state )
                return state;

            // Leaving an earlier chat for a place ends the reading: the conversation is the current chat again.
            const read = opened.viewing !== null && opened.place !== 'chat'
                ? planInTranscript( { ...opened, opening: null, conversationId: opened.viewing.activeId, transcript: opened.viewing.held,
                    viewing: null } )
                : opened;
            // A place the person goes to themselves is what they want to see, so the conversation folds back to it; where
            // Mila takes them it stays risen (reduceTurnWent).
            const shown = read.raised ? { ...read, raised: false } : read;
            const left = shown.creation === null ? shown : { ...shown, creation: null };

            return left.askingForProject ? { ...left, askingForProject: false } : left;
        }

        // A chat begun from the bar takes the attachments waiting in it, which the new conversation would clear.
        case 'attachments.keep':
            return { ...state, attachments: message.attachments };

        // From the window, not the session: who is signed in to this computer, the app's version, and the
        // third-party licences it carries, each by an id the window gave and its name.
        case 'about':
            return { ...state, about: reduceAbout( message ) };

        case 'attachment.add':
            return reduceAttachmentAdd( state, message );

        case 'attachment.remove':
            return reduceAttachmentRemove( state, message );

        case 'models.refresh':
            return reduceModelsRefresh( state, message );

        case 'license':
            return reduceLicense( state, message );

        // Accepting moves on to the model at once; a refusal keeps the licence's pane, which then says why.
        case 'license.accept':
            return { ...state, licenseError: null, setupStep: onboardingPathShowing( state ) ? nextStep( state, 'license' ) : 'model' };

        // The person agreed to the download on Getting Mila Ready, and goes on while it runs (AssistantOnboarding.md 4.3).
        case 'onboarding.download':
            return { ...state, modelsError: null, setupStep: nextStep( state, 'ready' ) };

        // The end of the panes: a new install waits for Mila if it is not ready, and an update opens the workspace.
        case 'onboarding.panes_done':
            return onboardingRunning( state ) ? { ...state, setupStep: 'finished' } : { ...state, setupStep: 'done', place: 'workspace' };

        // The page's alone, never sent: moving through the first-run setup (AssistantOnboarding.md 4.1).
        case 'license.read':
            return { ...state, licenseRead: true };

        case 'setup.continue':
            return reduceSetupContinue( state );

        case 'setup.done':
            return { ...state, setupStep: 'done', place: 'workspace' };

        // An install from the setup's model pane ends on its conclusion once the model is loaded.
        case 'model.install':
            return {
                ...state,
                modelsError: null,
                installAsked: message.name,
                setupInstalling: state.setupInstalling || setupPane( state ) === 'model'
            };

        // A cancelled install leaves the setup on its model pane, to install it again or skip.
        case 'model.install_stop':
            return { ...state, setupInstalling: false, installAsked: null };

        case 'model.load':
        case 'model.remove':
            return { ...state, modelsError: null };

        default:
            return state;
    }
}

/**
 * A different model means the session cleared its history, as /model load does, so the
 * transcript and any attachment not yet sent go with it.
 */
function reduceSessionState( state, message )
{
    const stream = message.streams.length > 0 ? message.streams[ 0 ] : null;
    const conversationId = stream === null ? null : stream.conversation_id;
    const modelChanged = state.session !== null && state.session.model !== message.model;
    const transcript = modelChanged ? [] : state.transcript;
    const attachments = modelChanged ? [] : state.attachments;

    // An install that stopped or failed sends no last progress; the session idle says it is over. Idle after busy ends
    // one asked for that never reported, as when every file was already in the store.
    const installEnded = !message.busy && state.progress !== null && state.progress.task === 'install';
    const progress = installEnded ? null : state.progress;
    const workEnded = !message.busy && state.session !== null && state.session.busy;
    const installAsked = workEnded ? null : state.installAsked;

    // The setup's screens were gone through and its chat stored: what is left of the setup is that chat, which waits under
    // Needs you, so a launch opens the Workspace (walk, 2026-12-01).
    const screensOver = message.panes_done === true && typeof message.setup_conversation === 'string';
    const setupStep = screensOver ? 'done' : state.setupStep;

    // A chat viewed stays shown; the session's chat is the active one, its transcript held (4.7). Once the session holds
    // the chat shown, nothing is viewed.
    if ( state.viewing !== null && conversationId !== state.conversationId )
    {
        const viewing = { ...state.viewing, activeId: conversationId, held: modelChanged ? [] : state.viewing.held };

        return { ...state, session: message, viewing, transcript, attachments, progress, installAsked, setupStep };
    }

    return { ...state, session: message, conversationId, transcript, attachments, progress, installAsked, setupStep, viewing: null };
}

/**
 * A reply that ends while the person is away from its conversation is marked replied, which the line over the input says
 * until they go back to it.
 */
function settleReplied( before, after, message )
{
    if ( message.type === 'turn.end' && after.conversationId !== null && after.viewing === null && after.place !== 'chat'
        && !conversationShowsExchange( after ) )
        return after.replied === after.conversationId ? after : { ...after, replied: after.conversationId };

    if ( after.replied === null || after === before )
        return after;

    const seen = after.conversationId === after.replied && ( after.place === 'chat' || conversationShowsExchange( after ) );

    return seen ? { ...after, replied: null } : after;
}

/** A reply's message, reduced into the active chat's transcript held aside while another chat is shown (4.7). */
function reduceInActiveChat( state, message )
{
    const viewing = state.viewing;
    const reduced = reduce( { ...state, viewing: null, conversationId: viewing.activeId, transcript: viewing.held }, message );

    return { ...reduced, conversationId: state.conversationId, transcript: state.transcript,
        viewing: { ...viewing, activeId: reduced.conversationId, held: reduced.transcript } };
}

/**
 * A chat opened, which only shows it (4.7): the active chat's transcript is held for any reply to go on writing, and the
 * active chat asked for again is the one held.
 */
function reduceConversationViewed( state, message )
{
    const activeId = state.viewing === null ? activeChatId( state ) : state.viewing.activeId;
    const held = state.viewing === null ? state.transcript : state.viewing.held;

    // The current chat, asked for by the page that had not loaded it (after a reload), is loaded where it is kept.
    if ( message.id === activeId && state.viewing === null )
    {
        const loaded = state.transcript.length === 0 ? planInTranscript( reduceConversationLoaded( { ...state, opening: null }, message ) ) : state;

        return { ...loaded, ...chatPlace( state, message ), opening: null };
    }

    if ( message.id === activeId )
        return reduce( state, { type: 'conversation.return' } );

    const shown = planInTranscript( reduceConversationLoaded( state, message ) );
    const viewing = { activeId, held, project: message.project ?? null, folder: message.folder ?? null, ended: message.ended === true };
    const home = chatContext( state, message );

    // A project's chat is read over the project, which stays in focus.
    if ( home !== null )
        return { ...shown, place: 'project', projectId: home, raised: true, barOwned: true, viewing };

    return { ...shown, place: 'chat', viewing };
}

/** Where a chat shows: over its project, which is in focus, or with the pane to itself for a Workspace chat. */
function chatPlace( state, item )
{
    const home = chatContext( state, item );

    return home === null ? { place: 'chat' } : { place: 'project', projectId: home, raised: true, barOwned: true };
}

/** The project a chat is kept in, while it is stored, or null for the Workspace. */
export function chatContext( state, item )
{
    const project = item?.project ?? null;

    return typeof project === 'string' && state.projects.some( ( stored ) => stored.id === project ) ? project : null;
}

/** Whether @p message is written in another context than the current chat's, which has something in it. */
function writtenElsewhere( state, message )
{
    const current = currentChat( state );

    if ( current === null || state.transcript.length === 0 || state.viewing !== null )
        return false;

    const focus = typeof message.focus === 'string' && state.projects.some( ( project ) => project.id === message.focus ) ? message.focus : null;

    return chatContext( state, current ) !== focus;
}

/** The chat Mila works in, the one the session holds (4.7), or null. */
export function activeChatId( state )
{
    const streams = state.session === null || !Array.isArray( state.session.streams ) ? [] : state.session.streams;

    return streams.length > 0 ? streams[ 0 ].conversation_id ?? null : null;
}

/**
 * The session as the shown chat has it: the session's own, or, for a chat viewed, its project, folder and whether it is
 * the setup's, ended, with nothing allowed, since the session does not hold it (4.7).
 */
export function shownSession( state )
{
    if ( state.session === null || state.viewing === null )
        return state.session;

    return { ...state.session, project: state.viewing.project, folder: state.viewing.folder, folder_access: 'read',
        folder_from_project: false, ended: state.viewing.ended, allowed_for_chat: [] };
}

/** Whether a call made a plan: `make_plan`, or `propose_plan` in a chat stored before 2026-12-13. */
export function isPlanCall( name )
{
    return name === 'make_plan' || name === 'propose_plan';
}

/**
 * Each project's plan, kept on the call that made it: the conversation shows a plan where it was made, each step as it
 * stands (MilaAssistant.md 3.1), in the chat under way and in one only viewed. A project has one plan and any of its chats
 * may have made it, so a call whose plan was replaced keeps what it last showed.
 */
function planInTranscript( state )
{
    const plans = new Map( state.projects.filter( ( project ) => project.plan ).map( ( project ) => [ project.plan.id, project.plan.steps ] ) );
    let changed = false;

    const transcript = state.transcript.map( ( entry ) =>
    {
        const made = madePlan( entry );
        const plan = made === undefined ? undefined : plans.get( made.planId );

        if ( plan === undefined || JSON.stringify( made.plan ?? null ) === JSON.stringify( plan ) )
            return entry;

        changed = true;

        return updateToolBlock( entry, made.callId, { plan } );
    } );

    return changed ? { ...state, transcript } : state;
}

function readArguments( block )
{
    try
    {
        const parsed = JSON.parse( block.arguments );

        return parsed !== null && typeof parsed === 'object' ? parsed : {};
    } catch {
        return {};
    }
}

/**
 * The call where step @p index (from 0) of the chat's plan began, as a block id in @p transcript, or null when none is
 * there: step 1 at the latest approved proposal, each later one at the first update_step after it that marks the step
 * before it finished or marks it or a later one, since a step marked starts the next and closes the earlier ones
 * (Assistant.TaskPlan).
 */
export function stepStartBlock( transcript, index )
{
    const calls = transcript.filter( ( entry ) => entry.kind === 'assistant' ).flatMap( ( entry ) => entry.blocks )
        .filter( ( block ) => block.kind === 'tool' && block.result !== null && !block.isError && block.decision !== 'deny' );
    const proposed = calls.findLastIndex( ( block ) => isPlanCall( block.name ) );

    if ( proposed < 0 )
        return null;

    if ( index === 0 )
        return calls[ proposed ].id;

    const number = index + 1;
    const began = calls.slice( proposed + 1 ).find( ( block ) =>
    {
        if ( block.name !== 'update_step' )
            return false;

        const marked = readArguments( block );

        return marked.step >= number || ( marked.step === number - 1 && ( marked.status === 'done' || marked.status === 'skipped' ) );
    } );

    return began === undefined ? null : began.id;
}

function appendEntry( state, entry )
{
    const identifier = 'entry-' + state.nextEntryNumber;
    const identified = { ...entry, id: identifier };

    return { ...state, transcript: [ ...state.transcript, identified ], nextEntryNumber: state.nextEntryNumber + 1 };
}

/** Asking the publisher is under way until its list comes back; an earlier failure to list is asked again. */
function reduceModelsRefresh( state, message )
{
    if ( !message.online )
        return state;

    const modelsError = state.modelsError !== null && state.modelsError.during === 'models' ? null : state.modelsError;

    return { ...state, publishedRequested: true, modelsError };
}

function reduceAbout( message )
{
    const given = Array.isArray( message.licences ) ? message.licences : [];
    const licences = given
        .filter( ( entry ) => entry !== null && typeof entry === 'object' && typeof entry.id === 'string' && typeof entry.name === 'string' )
        .map( ( entry ) => ( { id: entry.id, name: entry.name } ) );

    return { userName: message.user_name ?? '', version: message.version ?? '', licences };
}

/**
 * The licence the session carries and whether it is accepted. Accepted is done (AssistantOnboarding.md 4.1): a setup
 * that finds it accepted, on an earlier run, begins at the model, with no welcome.
 */
function reduceLicense( state, message )
{
    const license = { text: message.text, sha256: message.sha256, accepted: message.accepted, problem: message.problem };
    const changed = state.license !== null && state.license.sha256 !== message.sha256;
    const setupStep = message.accepted && state.setupStep === 'welcome' ? 'model' : state.setupStep;

    return { ...state, license, setupStep, licenseRead: changed ? false : state.licenseRead };
}

/** Continue from the welcome, to the licence: the only pane Continue leaves, since Accept leaves the licence's. */
function reduceSetupContinue( state )
{
    if ( onboardingPathShowing( state ) )
        return { ...state, setupStep: nextStep( state, currentStep( state ) ) };

    if ( state.setupStep === 'welcome' )
        return { ...state, setupStep: 'license' };

    return state;
}

/**
 * What an install or a load says as it ends is a conversation's line only once one has begun: before, the
 * header already names the model, and the empty conversation keeps its screen.
 */
function reduceInfo( state, message )
{
    const aboutModels = message.during === 'install' || message.during === 'load';

    if ( aboutModels && state.transcript.length === 0 )
        return state;

    const entry = { kind: 'info', text: message.text };

    return appendEntry( state, entry );
}

/**
 * A refused load or install, or a list the publisher did not give, is also kept for the models' screens and
 * Settings' Models, which covers the transcript while it is open, until the person's next load, install or remove.
 */
function reduceError( state, message )
{
    // A refused acceptance is said on the licence's pane, and the person is back on it.
    if ( message.during === 'license' )
        return { ...state, licenseError: message.text, setupStep: 'license' };

    // A drawer still waiting has its answer: what it asked for is no longer there.
    if ( state.creation !== null && state.creation.loaded === null && state.creation.problem === null )
        return { ...state, creation: { ...state.creation, problem: message.text } };

    const entry = { kind: 'error', text: message.text, during: message.during };
    const aboutModels = message.during === 'load' || message.during === 'install' || message.during === 'models';

    if ( !aboutModels )
        return appendEntry( state, entry );

    const modelsError = { text: message.text, during: message.during };
    const installAsked = message.during === 'install' ? null : state.installAsked;

    // Before a conversation has begun, a refusal is said where the models are offered, not as its first entry.
    if ( state.transcript.length === 0 )
        return { ...state, modelsError, installAsked };

    const added = appendEntry( state, entry );

    return { ...added, modelsError, installAsked };
}

function sentAttachment( attachment )
{
    return { kind: attachment.kind, name: attachment.name, previewUrl: attachment.previewUrl };
}

function reduceTurnSend( state, message )
{
    const included = state.attachments.filter( ( attachment ) => message.attachment_ids.includes( attachment.id ) );
    const attachments = included.map( sentAttachment );
    const pieces = message.parts?.filter( ( part ) => part.type === 'text' ).map( ( part ) => ( { source: part.source, text: part.text } ) );
    const entry = { kind: 'user', text: message.text, pieces, attachments };
    const added = appendEntry( state, entry );

    return { ...added, attachments: [] };
}

/** A chat opens with the pane to itself; anywhere else the place shows, and the conversation where it is at home. */
function reducePlaceOpen( state, message )
{
    if ( !places.includes( message.place ) )
        return state;

    if ( message.place === 'chat' )
        return { ...state, place: 'chat' };

    // A project comes into focus, or is previewed, by its id, and only while it is stored.
    const named = message.place === 'project' || message.place === 'preview';

    if ( named && !state.projects.some( ( project ) => project.id === message.project ) )
        return state;

    const projectId = message.place === 'project' ? message.project : state.projectId;
    const previewId = message.place === 'preview' ? message.project : state.previewId ?? null;

    // The project whose explorer a preview was chosen in stays beside it; none is the Workspace's.
    const previewFrom = message.place === 'preview' ? ( typeof message.from === 'string' ? message.from : null ) : state.previewFrom ?? null;

    // A project newly in focus shows its app, if it has one (AssistantProjectApps.md 4.1).
    const appShown = message.place === 'project' && projectId !== state.projectId ? true : state.appShown;

    return { ...state, place: message.place, projectId, previewId, previewFrom, appShown };
}

/** A project's app, or that it has none; anything else from the session is no app. */
function reduceAppLoaded( state, message )
{
    if ( typeof message.project !== 'string' )
        return state;

    // `kit` is the version of the kit the app was written for, or null for an app that draws without it.
    const app = message.app;
    const given = app !== null && typeof app === 'object' && typeof app.html === 'string'
        ? { name: typeof app.name === 'string' && app.name.length > 0 ? app.name : 'App', html: app.html,
            kit: Number.isSafeInteger( app.kit ) ? app.kit : null } : null;

    // A new version is drawn afresh, so what failed before is no longer known to.
    const { [ message.project ]: _, ...failures } = state.appFailures ?? {};

    return { ...state, apps: { ...state.apps, [ message.project ]: given }, appFailures: failures };
}

/** Whether the app of project @p projectId failed to draw since its version loaded. */
export function appFailed( state, projectId )
{
    return state.appFailures?.[ projectId ] !== undefined;
}

/** Whether the app of project @p projectId drew nothing at all, so the window shows its own message in its place. */
export function appFailedWhole( state, projectId )
{
    return state.appFailures?.[ projectId ] === 'whole';
}

/** The projects whose apps failed to draw, each waiting on the person. */
export function brokenApps( state )
{
    return state.projects.filter( ( project ) => typeof project.app === 'string' && appFailed( state, project.id ) );
}

/** A project that is no longer stored is not shown: its page goes back to all projects. */
function reduceProjectsList( state, message )
{
    const items = Array.isArray( message.items ) ? message.items : [];
    const previewGone = state.place === 'preview' && !items.some( ( project ) => project.id === state.previewId );
    const listed = previewGone ? { ...state, projects: items, place: 'projects', previewId: null } : { ...state, projects: items };
    const stillThere = state.projectId !== null && items.some( ( project ) => project.id === state.projectId );

    if ( stillThere || state.projectId === null )
        return listed;

    return { ...listed, projectId: null, place: listed.place === 'project' ? 'projects' : listed.place };
}

/** The latest events replace what was shown; a page asked for further back is added after them. */
function reduceActivityList( state, message )
{
    const items = Array.isArray( message.items ) ? message.items : [];
    const events = state.eventsPaging ? [ ...state.events, ...items ] : items;

    return { ...state, events, eventsBefore: message.before ?? null, eventsPaging: false };
}

/** The open chat deleted, the session starts a new conversation, which is the bar's; the pane goes to all chats. */
function reduceConversationDelete( state, message )
{
    if ( message.id !== state.conversationId )
        return state;

    const place = state.place === 'chat' ? 'chats' : state.place;

    return { ...state, place, conversationId: null, transcript: [], attachments: [], barOwned: true };
}

function reduceTurnBegin( state, message )
{
    const turn = {
        kind: 'assistant',
        id: message.turn_id,
        blocks: [],
        rounds: [],
        thoughtBreak: false,
        streaming: true,
        finish: null,
        answer: null
    };

    return { ...state, conversationId: message.conversation_id, transcript: [ ...state.transcript, turn ] };
}

function updateTurn( state, turnId, update, message )
{
    const index = state.transcript.findIndex( ( entry ) => entry.kind === 'assistant' && entry.id === turnId );

    if ( index < 0 )
        return state;

    const transcript = state.transcript.slice();
    transcript[ index ] = update( transcript[ index ], message );

    return { ...state, transcript };
}

function replaceLastBlock( turn, block )
{
    const blocks = turn.blocks.slice();
    blocks[ blocks.length - 1 ] = block;

    return blocks;
}

function lastBlock( turn )
{
    return turn.blocks.length > 0 ? turn.blocks[ turn.blocks.length - 1 ] : null;
}

function reduceTurnText( turn, message )
{
    const last = lastBlock( turn );
    const kind = message.channel === 'thought' ? 'thought' : 'answer';
    const continues = last !== null && last.kind === kind && !( kind === 'thought' && turn.thoughtBreak );

    // The round's tokens so far, sent with a thought so its label moves while it is written.
    const liveTokens = message.tokens === undefined ? null : message.tokens;

    if ( continues )
    {
        const extended = { ...last, text: last.text + message.text, liveTokens };

        return { ...turn, blocks: replaceLastBlock( turn, extended ) };
    }

    const block = {
        kind,
        id: turn.id + ':' + turn.blocks.length,
        round: message.round,
        text: message.text,
        tokens: null,
        liveTokens
    };

    return { ...turn, blocks: [ ...turn.blocks, block ], thoughtBreak: false };
}

function reduceThoughtBreak( turn )
{
    return { ...turn, thoughtBreak: true };
}

function reduceToolCall( turn, message )
{
    const block = {
        kind: 'tool',
        id: turn.id + ':' + turn.blocks.length,
        turnId: turn.id,
        callId: message.call_id,
        round: message.round,
        name: message.name,
        summary: message.summary,
        arguments: message.arguments,
        result: null,
        isError: false,
        choices: null,
        reaches: null,
        changesFolder: null,
        hasRead: null,
        notInYourWords: null,
        decision: null,
        notRun: false,
        went: null,
        offer: null,
        placed: message.placed === true
    };

    return { ...turn, blocks: [ ...turn.blocks, block ] };
}

/**
 * A compaction's line in the turn: begun, then done or failed, in one block, so it reads as one step like a call. A
 * compaction that begins after another has ended is a block of its own.
 */
function reduceCompaction( turn, message )
{
    const change = {
        phase: message.phase,
        tokensBefore: message.tokens_before ?? null,
        tokensAfter: message.tokens_after ?? null,
        droppedTurns: message.dropped_turns ?? 0,
        text: message.text ?? ''
    };
    const last = lastBlock( turn );

    if ( message.phase !== 'began' && last !== null && last.kind === 'compaction' && last.phase === 'began' )
        return { ...turn, blocks: replaceLastBlock( turn, { ...last, ...change, tokensBefore: change.tokensBefore ?? last.tokensBefore } ) };

    const block = { kind: 'compaction', id: turn.id + ':' + turn.blocks.length, round: message.round, ...change };

    return { ...turn, blocks: [ ...turn.blocks, block ] };
}

function updateToolBlock( turn, callId, change )
{
    const index = turn.blocks.findIndex( ( block ) => block.kind === 'tool' && block.callId === callId );

    if ( index < 0 )
        return turn;

    const blocks = turn.blocks.slice();
    blocks[ index ] = { ...blocks[ index ], ...change };

    return { ...turn, blocks };
}

function reduceToolApproval( turn, message )
{
    const change = { choices: message.choices, reaches: message.reaches ?? null, changesFolder: message.changes_folder ?? null,
        hasRead: message.has_read ?? null, notInYourWords: message.not_in_your_words ?? null,
        inWhatYouBrought: message.in_what_you_brought === true,
        projectFolders: Array.isArray( message.folders ) ? message.folders : [],
        places: Array.isArray( message.places ) ? message.places : [],
        search: message.search ?? null,
        proposed: message.project !== null && typeof message.project === 'object' ? message.project : null };

    return updateToolBlock( turn, message.call_id, change );
}

/**
 * The page's own answer: the choices go at once, so a second click has nothing to answer.
 */
function reduceToolDecision( turn, message )
{
    const change = { choices: null, decision: message.decision };

    return updateToolBlock( turn, message.call_id, change );
}

/**
 * Mila took the pane somewhere (AssistantInterface.md 5.2): the call keeps the line saying where, and the pane goes
 * there, as a click would take it. Asked from the open chat, the chat rises over the place while its reply goes on. A
 * chat other than the one replying opens once the reply ends, since the session holds one conversation at a time.
 */
function reduceTurnWent( state, message )
{
    const went = { place: message.place, text: message.text };
    const updated = updateTurn( state, message.turn_id, ( turn ) => updateToolBlock( turn, message.call_id, { went } ), message );
    const place = message.place ?? {};

    if ( place.view === 'chat' )
        return place.id === updated.conversationId ? updated : { ...updated, wentToChat: place.id };

    // The conversation goes with the person, risen over the place Mila took them to (AssistantMasterSession.md 7).
    const marked = { ...updated, barOwned: true, raised: true };

    if ( place.view === 'project' )
        return reducePlaceOpen( marked, { type: 'place.open', place: 'project', project: place.id } );

    if ( !places.includes( place.view ) || place.view === 'preview' )
        return marked;

    return reducePlaceOpen( marked, { type: 'place.open', place: place.view } );
}

/** The record kept on a call shown in the transcript, changed; the call ids of one chat are its own. */
function offerInTranscript( state, callId, offer )
{
    let changed = false;

    const transcript = state.transcript.map( ( entry ) =>
    {
        const block = entry.kind === 'assistant'
            ? entry.blocks.find( ( candidate ) => candidate.kind === 'tool' && candidate.callId === callId ) : undefined;

        if ( block === undefined || JSON.stringify( block.offer ?? null ) === JSON.stringify( offer ) )
            return entry;

        changed = true;

        return updateToolBlock( entry, callId, { offer } );
    } );

    return changed ? { ...state, transcript } : state;
}

/**
 * A project undone on the overview reaches the open chat's transcript from the list, where the session keeps every
 * chat's records.
 */
function syncOffers( state )
{
    const chat = currentChat( state );

    if ( chat === null || !Array.isArray( chat.offers ) )
        return state;

    let synced = state;

    for ( const offer of chat.offers )
    {
        const { message, call_id: callId, ...kept } = offer;

        synced = offerInTranscript( synced, callId, kept );
    }

    return synced;
}

function reduceToolResult( turn, message )
{
    const change = { result: message.result, isError: message.is_error, choices: null, planId: message.plan_id ?? null };

    return updateToolBlock( turn, message.call_id, change );
}

/**
 * A call with no result when the reply ends was never run: the reply was stopped before it, or
 * while it waited for the person.
 */
function markNotRun( block )
{
    if ( block.kind !== 'tool' || block.result !== null )
        return block;

    return { ...block, choices: null, notRun: true };
}

function reduceRoundEnd( turn, message )
{
    const round = {
        round: message.round,
        prefillMs: message.prefill_ms,
        tokensPerSecond: message.tokens_per_second,
        tokens: message.tokens,
        thoughtTokens: message.thought_tokens,
        finish: message.finish
    };

    const blocks = turn.blocks.map( ( block ) => labelThought( block, message ) );

    return { ...turn, blocks, rounds: [ ...turn.rounds, round ] };
}

function labelThought( block, message )
{
    if ( block.kind !== 'thought' || block.round !== message.round || block.tokens !== null )
        return block;

    return { ...block, tokens: message.thought_tokens };
}

function reduceTurnEnd( turn, message )
{
    const blocks = turn.blocks.map( markNotRun );

    // The reply is stored as this message of the conversation.
    const stored = Number.isInteger( message.message ) ? message.message : null;

    return { ...turn, blocks, streaming: false, finish: message.finish, answer: message.answer, message: stored };
}

/** What Mila remembers of the person from one chat, kept or waiting (AssistantPersonRecord.md 3.1). */
export function rememberedFrom( state, conversationId )
{
    return ( state.session?.person_record ?? [] ).filter( ( entry ) => entry.from?.conversation === conversationId );
}

/**
 * A stored message's words with where each came from, and its pictures, which the window serves from the chat's own
 * folder (Specifications/Agents/Messages.md 8.3, 8.4).
 */
function storedMessage( stored, conversationId )
{
    const carried = stored.attachments ?? [];

    if ( !Array.isArray( stored.content ) )
        return { text: stored.content, attachments: carried };

    const pieces = stored.content.filter( ( part ) => part.type === 'text' ).map( ( part ) => ( { source: part.source, text: part.text } ) );
    const pictures = stored.content.filter( ( part ) => part.type === 'image' );
    const attachments = pictures.map( ( picture ) =>
    {
        const shown = /\.(jpg|png|webp)$/.test( picture.file ?? '' );

        return { kind: 'image', name: picture.name ?? '', previewUrl: shown ? '/chat-pictures/' + conversationId + '/' + picture.file : null };
    } );

    return { text: pieces.map( ( piece ) => piece.text ).join( '' ), pieces, attachments: [ ...carried, ...attachments ] };
}

function reduceConversationLoaded( state, message )
{
    let entries = [];
    let number = state.nextEntryNumber;

    for ( const [ position, stored ] of message.messages.entries() )
    {
        if ( stored.role === 'tool' )
            continue;

        const identifier = 'entry-' + number;
        number = number + 1;

        if ( stored.role === 'user' )
        {
            const user = { kind: 'user', id: identifier, ...storedMessage( stored, message.id ), app: stored.app === true };
            entries = [ ...entries, user ];

            continue;
        }

        const assistant = { ...storedAssistantTurn( identifier, stored ), message: position };
        entries = [ ...entries, assistant ];
    }

    return { ...state, conversationId: message.id, transcript: withOwnPlan( entries, message.plan ), attachments: [], nextEntryNumber: number };
}

/** A chat stored while a plan was kept with its chat, that plan drawn on the last call that made one. */
function withOwnPlan( entries, plan )
{
    const index = Array.isArray( plan ) ? entries.findLastIndex( ( entry ) => madePlan( entry ) !== undefined ) : -1;

    return index < 0 ? entries : entries.with( index, updateToolBlock( entries[ index ], madePlan( entries[ index ] ).callId, { plan } ) );
}

/** The last call of a reply that made a plan, or undefined. */
function madePlan( entry )
{
    return entry.kind !== 'assistant' ? undefined : entry.blocks.filter( ( block ) => block.kind === 'tool' && isPlanCall( block.name )
        && block.result !== null && !block.isError && block.decision !== 'deny' ).pop();
}

function storedAssistantTurn( identifier, stored )
{
    // The app's line where the person's words answered an offer (5.4): no model wrote it.
    if ( stored.app === true )
    {
        return { kind: 'assistant', id: identifier, app: true, blocks: [ { kind: 'app', id: identifier + ':app', text: stored.content } ],
            rounds: [], summary: null, thoughtBreak: false, streaming: false, finish: 'stop', answer: '' };
    }

    const blocks = [];

    if ( stored.thought !== null && stored.thought.length > 0 )
    {
        const thought = { kind: 'thought', id: identifier + ':thought', round: 1, text: stored.thought, tokens: null };
        blocks.push( thought );
    }

    const toolCalls = stored.tool_calls === null ? [] : stored.tool_calls;

    for ( const call of toolCalls )
    {
        const tool = storedToolBlock( identifier, call );
        blocks.push( tool );
    }

    const answer = { kind: 'answer', id: identifier + ':answer', round: 1, text: stored.content, tokens: null };
    blocks.push( answer );

    const summary = stored.stats === null ? null : storedSummary( stored.stats );
    const finish = stored.stats === null ? 'stop' : stored.stats.finish;

    return {
        kind: 'assistant',
        id: identifier,
        blocks,
        rounds: [],
        summary,
        thoughtBreak: false,
        streaming: false,
        finish,
        answer: stored.content
    };
}

function storedToolBlock( identifier, call )
{
    return {
        kind: 'tool',
        id: identifier + ':' + call.call_id,
        turnId: identifier,
        callId: call.call_id,
        round: 1,
        name: call.name,
        summary: call.summary,
        arguments: call.arguments,
        result: call.result,
        isError: call.is_error,
        choices: null,
        decision: call.decision,
        notRun: call.result === null,
        went: call.went ?? null,
        offer: call.offer ?? null,
        placed: call.placed === true,
        planId: call.plan_id ?? null
    };
}

function storedSummary( stats )
{
    return {
        prefillMs: stats.prefill_ms,
        tokensPerSecond: stats.tokens_per_second,
        tokens: stats.tokens,
        rounds: stats.rounds
    };
}

function reduceAttachmentAdd( state, message )
{
    const attachment = {
        id: message.attachment_id,
        kind: message.kind,
        name: message.name,
        previewUrl: message.previewUrl === undefined ? null : message.previewUrl,
        status: 'pending',
        sizeBytes: null,
        reason: null
    };

    return { ...state, attachments: [ ...state.attachments, attachment ] };
}

function reduceAttachmentAccepted( state, message )
{
    const change = { status: 'accepted', sizeBytes: message.size_bytes };

    return updateAttachment( state, message.attachment_id, change );
}

function reduceAttachmentRefused( state, message )
{
    const change = { status: 'refused', reason: message.reason };

    return updateAttachment( state, message.attachment_id, change );
}

function reduceAttachmentRemove( state, message )
{
    const attachments = state.attachments.filter( ( attachment ) => attachment.id !== message.attachment_id );

    return { ...state, attachments };
}

function updateAttachment( state, attachmentId, change )
{
    const attachments = state.attachments.map( ( attachment ) => attachment.id === attachmentId ? { ...attachment, ...change } : attachment );

    return { ...state, attachments };
}

function reduceLog( state, message )
{
    const entry = { level: message.level, text: message.text };
    const logs = [ ...state.logs, entry ];
    const kept = logs.length > logLimit ? logs.slice( logs.length - logLimit ) : logs;

    return { ...state, logs: kept };
}

// ---- Derived values --------------------------------------------------------------------------

/**
 * A reply's figures across its rounds: prefill summed, tokens summed, and the decode rate over
 * all of them -- each round's decode time is its tokens over its rate.
 */
export function summarizeTurn( turn )
{
    if ( turn.summary !== undefined && turn.summary !== null )
        return turn.summary;

    if ( turn.rounds.length === 0 )
        return null;

    let prefillMs = 0;
    let tokens = 0;
    let decodeSeconds = 0;

    for ( const round of turn.rounds )
    {
        prefillMs = prefillMs + round.prefillMs;
        tokens = tokens + round.tokens;

        if ( round.tokensPerSecond > 0 )
            decodeSeconds = decodeSeconds + round.tokens / round.tokensPerSecond;
    }

    const tokensPerSecond = decodeSeconds > 0 ? tokens / decodeSeconds : 0;

    return { prefillMs, tokensPerSecond, tokens, rounds: turn.rounds.length };
}

/**
 * What the app is doing to the model, in a word for the header, or null when it is doing nothing: its memory coming
 * back, then a load, a rebuild or an install under way.
 */
export function appStatus( state )
{
    if ( state.restore !== null )
        return state.restore.label;

    const progress = state.progress;

    if ( progress === null || ( progress.total !== null && progress.done >= progress.total ) )
        return null;

    // The model a load opens is already the picker's name.
    return progress.task === 'load' || progress.task === 'rebuild' ? 'Loading' : progress.label;
}

/**
 * What an empty conversation shows. With no model loaded or loading: the installed models to choose from, or,
 * with none installed, the first run; nothing until the session has said which. A model being loaded
 * is shown as the screen it is about to have, since the header already says it is loading.
 */
export function emptyScreen( state )
{
    const session = state.session;

    if ( session === null )
        return null;

    // While the setup is under way past its screens, its model is on its way: the session reads the hub's list before it
    // loads, and the choose-a-model screen flashed between (walk, 2026-12-01, the launch part way through it).
    const setupModelComing = onboardingRunning( state ) && session.panes_done === true && typeof session.setup_conversation === 'string';

    if ( session.model === null && !session.loading && !setupModelComing )
    {
        if ( !state.modelsKnown )
            return null;

        return state.installedModels.length > 0 ? 'choose-model' : 'first-run';
    }

    return 'home';
}

/**
 * Where a first run stands (AssistantOnboarding.md 4): the publisher not yet asked, being asked, unreachable,
 * a model suggested for this computer, or none of its models running here.
 */
export function firstRunStep( state )
{
    if ( state.modelsError !== null && state.modelsError.during === 'models' )
        return 'unreachable';

    if ( state.publishedModels === null )
        return state.publishedRequested ? 'asking' : 'not-asked';

    return state.suggestedModel !== null ? 'suggested' : 'none-fits';
}

/** The published model the planner suggests for this computer, or null. */
export function suggestedModel( state )
{
    if ( state.publishedModels === null || state.suggestedModel === null )
        return null;

    return state.publishedModels.find( ( model ) => model.name === state.suggestedModel ) ?? null;
}

/**
 * Whether the page is asking for a model: an empty conversation on the first-run or choose-a-model screen. The
 * screen is then the one way forward, so the header's model menu and the message box are not shown beside it.
 */
export function isAskingForModel( state )
{
    // The setup is the one way forward too, its conclusion included.
    if ( setupPane( state ) !== null )
        return true;

    const screen = emptyScreen( state );

    const asking = screen === 'first-run' || screen === 'choose-model';

    return state.transcript.length === 0 && asking;
}

/**
 * The first-run setup's pane (AssistantOnboarding.md 4.1), or null when it is not showing: until the licence is
 * accepted, its welcome and the licence; then, with nothing installed, the welcome and the model; and once the
 * model it installed is loaded, the conclusion until Done. Nothing until the session has said where the licence
 * stands.
 */
export function setupPane( state )
{
    if ( state.session === null || state.license === undefined || state.license === null )
        return null;

    if ( state.setupStep === 'done' && state.license.accepted )
        return null;

    // One path for a new install and an update (AssistantOnboarding.md 4.3, round 9): each step that has nothing to do
    // is passed over.
    if ( onboardingPathShowing( state ) )
    {
        const step = currentStep( state );

        // The full Getting Mila Ready pane is for a person who reaches the end before Mila is ready. With the model
        // already loaded, the pane they finished on stays until the interview's chat opens, a moment later, rather than
        // the other flashing between (walk, 2026-11-30: the last setup screen flashed).
        if ( step === 'finished' )
            return state.setupStep === 'finished' && state.session.model !== null ? 'capabilities' : 'getting-ready';

        return step;
    }

    if ( !state.license.accepted )
        return state.setupStep === 'welcome' ? 'welcome' : 'license';

    if ( state.setupInstalling )
        return setupInstallPane( state );

    // A line the session said before the setup, a setting it could not read, does not end it; a conversation does.
    const conversed = state.transcript.some( ( entry ) => entry.kind === 'user' || entry.kind === 'assistant' );

    if ( emptyScreen( state ) !== 'first-run' || conversed )
        return null;

    return state.setupStep;
}

/** Whether the session is onboarding: due, or begun and not yet ended by the interview (AssistantOnboarding.md 4.4). */
export function onboardingRunning( state )
{
    const onboarding = state.session === null ? null : state.session.onboarding;

    return onboarding === 'due' || onboarding === 'started';
}

/** Whether this version has something new to show a person updating to it, and they have not yet been through it. */
export function updateShowing( state )
{
    return state.session !== null && typeof state.session.whats_new === 'string' && state.session.panes_done !== true;
}

/**
 * Whether the onboarding's one path shows (AssistantOnboarding.md 4.3, round 9): a new install's onboarding, unless the
 * model hub was read and no onboarding model runs here, which the model pane then says; or an update with something
 * new.
 */
export function onboardingPathShowing( state )
{
    if ( state.session === null || state.setupStep === 'done' )
        return false;

    if ( onboardingRunning( state ) )
        return !( state.publishedModels !== null && state.onboardingModel === null );

    return updateShowing( state );
}

const onboardingOrder = [ 'welcome', 'license', 'ready', 'capabilities', 'finished' ];

/** Whether a step of the path has something to do now. */
function stepDue( state, step )
{
    if ( step === 'license' )
        return state.license !== null && !state.license.accepted;

    if ( step === 'ready' )
        return onboardingRunning( state ) && state.session.onboarding_agreed !== true;

    if ( step === 'finished' )
        return onboardingRunning( state );

    return true;
}

/** The step after this one that has something to do; 'done' past the end. */
function nextStep( state, step )
{
    const start = onboardingOrder.indexOf( step ) + 1;
    const found = onboardingOrder.slice( start ).find( ( candidate ) => stepDue( state, candidate ) );

    return found ?? 'done';
}

/** The step the person is on: the one they reached, or the next with something to do when it no longer has. */
function currentStep( state )
{
    // Panes gone through on an earlier launch, with the interview still to end, are not shown again: Almost Ready
    // until Mila is ready, then the interview's chat (AssistantOnboarding.md 4.4).
    if ( onboardingRunning( state ) && state.session.panes_done === true )
        return 'finished';

    // A setup that began before the path, or found the licence accepted, starts at the welcome.
    const reached = onboardingOrder.includes( state.setupStep ) ? state.setupStep : 'welcome';

    if ( stepDue( state, reached ) )
        return reached;

    return nextStep( state, reached );
}

/** An install begun from the setup: its pane until the model is loaded, then the conclusion. */
function setupInstallPane( state )
{
    if ( state.session.model !== null )
        return 'conclusion';

    // A model installed and refused at its load is chosen among the installed, with the reason.
    const refused = state.modelsError !== null && state.modelsError.during === 'load';

    return refused && !state.session.loading ? null : 'model';
}

/**
 * Whether the page cannot yet tell if the first-run setup is due: the session has not said where the licence stands,
 * or, with it accepted, whether a model is installed. The window stays empty until it can, so the workspace is never
 * drawn only for the setup to cover it.
 */
export function isStarting( state )
{
    // A session that stopped or could not start says so in the workspace, which is then shown.
    if ( state.transcript.some( ( entry ) => entry.kind === 'error' ) )
        return false;

    if ( state.session === null || state.license === undefined || state.license === null )
        return true;

    if ( !state.license.accepted || state.setupStep === 'done' || onboardingPathShowing( state ) )
        return false;

    return state.session.model === null && !state.session.loading && !state.modelsKnown && state.modelsError === null;
}

/** Whether the page is in the first-run setup. Its sheet is then alone in the window; the workspace starts after it. */
export function isWelcoming( state )
{
    return setupPane( state ) !== null;
}

/**
 * The install under way, as its progress naming the model by `name`: from the moment it is asked for, with no total
 * until the session reports one; null when none is.
 */
export function installUnderWay( state )
{
    const progress = state.progress;

    if ( state.installAsked !== null )
        return { type: 'progress', task: 'install', name: state.installAsked, done: 0, total: null };

    if ( progress === null || progress.task !== 'install' || progress.total === null || progress.done >= progress.total )
        return null;

    return progress;
}

/** Whether a call suggested a project's instructions, which the person uses or declines. */
export function isSuggestion( block )
{
    return block.kind === 'tool' && block.offer?.kind === 'instructions';
}

/**
 * A reply's blocks as the conversation draws them while a plan runs (walk, 2026-12-07: a plan's run
 * condensed into a better flow): each step of the plan one section, in
 * the order the reply reached it, holding the thoughts and calls made during it and its own `update_step` calls; Mila's
 * words stay in the flow. What the reply did before its first `update_step` is the step that call marks. A reply that
 * marks no step is its blocks as they are.
 *
 * A block belongs to the step in progress when it was made: marked in progress, or the next one once a step is marked
 * done or skipped, as the session's plan starts it (MilaAssistant.md 3.1). A step marked closes the steps before it that
 * were still open, as the session's plan closes them.
 *
 * @param steps The plan's steps, `[{text}]`, for their words; a step with none is named by its number.
 * @return `[{kind: 'block', block}]` and `[{kind: 'step', id, number, text, status, blocks}]`, `status` `in_progress`,
 *         `done`, `skipped` or `failed`.
 */
export function planRunSections( entryId, blocks, steps )
{
    const marking = ( block ) =>
    {
        if ( block.kind !== 'tool' || block.name !== 'update_step' || block.isError )
            return null;

        try
        {
            const parsed = JSON.parse( block.arguments );

            return Number.isInteger( parsed.step ) && typeof parsed.status === 'string' ? parsed : null;
        }
        catch
        {
            return null;
        }
    };

    // A plan proposed starts its first step, as the session's does since 2026-12-12: what the person asks
    // for, the model does.
    const proposes = ( block ) => block.kind === 'tool' && isPlanCall( block.name ) && !block.isError && block.result !== null;

    if ( !blocks.some( ( block ) => marking( block ) !== null || proposes( block ) ) )
        return blocks.map( ( block ) => ( { kind: 'block', block } ) );

    const items = [];
    const sections = new Map();
    const known = Array.isArray( steps ) ? steps.length : 0;
    let current = null;

    // What the reply did before its first marking was that step's work, done before it was marked.
    let before = [];

    const sectionOf = ( number ) =>
    {
        if ( !sections.has( number ) )
        {
            const text = Array.isArray( steps ) && typeof steps[ number - 1 ]?.text === 'string' ? steps[ number - 1 ].text : 'Step ' + number;
            const section = { kind: 'step', id: entryId + ':step:' + number, number, text, status: 'in_progress', blocks: [] };

            sections.set( number, section );
            items.push( section );
        }

        return sections.get( number );
    };

    for ( const block of blocks )
    {
        // What waits for the person is never folded into a step.
        if ( isSuggestion( block ) )
        {
            items.push( { kind: 'block', block } );

            continue;
        }

        const marked = marking( block );

        if ( proposes( block ) )
        {
            items.push( ...before.map( ( held ) => ( { kind: 'block', block: held } ) ), { kind: 'block', block } );
            before = [];
            current = 1;

            continue;
        }

        if ( marked !== null )
        {
            const section = sectionOf( marked.step );

            section.blocks.push( ...before, block );
            before = [];

            if ( marked.status === 'in_progress' )
            {
                section.status = 'in_progress';
                current = marked.step;

                continue;
            }

            section.status = marked.status === 'skipped' || marked.status === 'failed' ? marked.status : 'done';

            for ( const [ number, earlier ] of sections )
            {
                if ( number < marked.step && earlier.status === 'in_progress' )
                    earlier.status = 'done';
            }

            // A failed step starts nothing after it, as the session's plan starts nothing.
            current = marked.status === 'failed' || ( known !== 0 && marked.step >= known ) ? null : marked.step + 1;

            continue;
        }

        // Mila's words are said to the person, never folded into a step.
        if ( block.kind === 'answer' || block.kind === 'app' )
        {
            items.push( { kind: 'block', block } );

            continue;
        }

        if ( current === null && sections.size === 0 )
        {
            before.push( block );

            continue;
        }

        if ( current === null )
        {
            items.push( { kind: 'block', block } );

            continue;
        }

        sectionOf( current ).blocks.push( block );
    }

    // A step the session closed itself -- the reply ended on a failed try with the step unmarked -- is shown as the
    // session holds it, not as still under way (2026-12-13: a failed step is marked as failed).
    for ( const section of sections.values() )
    {
        const held = Array.isArray( steps ) ? steps[ section.number - 1 ]?.status : undefined;

        if ( section.status === 'in_progress' && ( held === 'failed' || held === 'done' || held === 'skipped' ) )
            section.status = held;
    }

    // A reply still before its first marking shows what it has done so far as it is.
    return [ ...items, ...before.map( ( block ) => ( { kind: 'block', block } ) ) ];
}

export function isBusy( state )
{
    return state.session !== null && state.session.busy;
}

export function streamIdentifier( state )
{
    if ( state.session === null || state.session.streams.length === 0 )
        return null;

    return state.session.streams[ 0 ].stream_id;
}

function startOfDay( date )
{
    const year = date.getFullYear();
    const month = date.getMonth();
    const day = date.getDate();
    const midnight = new Date( year, month, day );

    return midnight.getTime();
}

function compareUpdatedDescending( left, right )
{
    return new Date( right.updated ).getTime() - new Date( left.updated ).getTime();
}

// ---- The workspace (AssistantInterface.md 4) ----------------------------------------------------

const overviewChats = 5;
const searchLimit = 12;

// The endings of a reply the person has to act on; a stop, a call or their own stop is not one.
const attentionEndings = [ 'length', 'context', 'error' ];

/** Every stored chat, the most recently changed first. */
export function chatsNewestFirst( state )
{
    return state.conversations.slice().sort( compareUpdatedDescending );
}

/** The open chat as the list names it, or null for a conversation not yet stored. */
export function currentChat( state )
{
    if ( state.conversationId === null )
        return null;

    return state.conversations.find( ( item ) => item.id === state.conversationId ) ?? null;
}

function planStopped( item )
{
    return Boolean( item.progress ) && item.progress.current !== null;
}

/**
 * Whether a chat's plan stopped on a failure rather than a question: a step it holds as failed, or a step left open by
 * a last reply with no words, which asked nothing (2026-12-19: *Answer Mila* meant nothing).
 */
function planFailed( item )
{
    if ( Array.isArray( item.plan ) && item.plan.some( ( step ) => step.status === 'failed' ) )
        return true;

    return planStopped( item ) && ( typeof item.reply_start !== 'string' || item.reply_start.trim() === '' );
}

/** Whether a chat is the setup's, with something still to accomplish (AssistantOnboarding.md 4.4, round 11). */
function setupUnfinished( item )
{
    return Array.isArray( item.setup ) && item.setup.length > 0;
}

function filesOf( item )
{
    return Array.isArray( item.wrote ) ? item.wrote : [];
}

/**
 * What a chat made (4.9, 8): each file it wrote, the most recent first. A file is named by its chat and its path, since
 * two chats may write the same name in different folders.
 */
export function madeIn( item )
{
    const made = filesOf( item ).map( ( file ) => ( { kind: 'file', path: file.path, tool: file.tool, time: file.time ?? null,
        disk: file.disk ?? null, item } ) );
    const when = ( entry ) => entry.time ?? item.updated ?? '';

    return made.sort( ( left, right ) => ( when( left ) < when( right ) ? 1 : when( left ) > when( right ) ? -1 : 0 ) );
}

/** What a project's chats made, the most recent first. */
export function madeInProject( state, projectId )
{
    const made = projectChats( state, projectId ).flatMap( madeIn );
    const when = ( entry ) => entry.time ?? entry.item.updated ?? '';

    return made.sort( ( left, right ) => ( when( left ) < when( right ) ? 1 : when( left ) > when( right ) ? -1 : 0 ) );
}

/**
 * What needs the person (4.3): a setup with something still to accomplish, a plan stopped short of its end, and a reply
 * that ended before it finished, newest first. The chat a reply is under way in needs nothing yet.
 */
export function needsYou( state )
{
    const working = isBusy( state ) ? activeChatId( state ) : null;
    const idle = chatsNewestFirst( state ).filter( ( item ) => item.id !== working );
    const rows = [];

    for ( const item of idle )
    {
        if ( setupUnfinished( item ) )
            rows.push( { kind: 'setup', item } );
        else if ( planFailed( item ) )
            rows.push( { kind: 'failed', item } );
        else if ( planStopped( item ) )
            rows.push( { kind: 'plan', item } );
        else if ( attentionEndings.includes( item.finish ) )
            rows.push( { kind: 'reply', item } );
    }

    return rows;
}

/**
 * What Mila noticed (4.3): each file it wrote that changed on disk since its last write, newest chat first. It is shown
 * beside what needs the person and waits on nobody, so it turns no project amber.
 */
export function changedOnDisk( state )
{
    const rows = [];

    for ( const item of chatsNewestFirst( state ) )
    {
        for ( const file of filesOf( item ) )
        {
            if ( file.disk === 'changed' )
                rows.push( { kind: 'changed', item, file } );
        }
    }

    return rows;
}

/** The projects with instructions Mila suggested, each waiting for the person to use or decline them. */
export function suggestedInstructions( state )
{
    return state.projects.filter( ( project ) => project.suggested_instructions !== null && typeof project.suggested_instructions === 'object' );
}

/**
 * The one action beside a project's *Next* (4.5), from the app's own records, never the note's words: answering a plan
 * stopped in one of its chats, or finishing a reply cut short there; null when nothing waits.
 */
export function projectNextAction( state, projectId )
{
    const row = needsYou( state ).find( ( candidate ) => candidate.item.project === projectId );

    if ( row === undefined )
        return null;

    // What Mila asked, or what failed, is the card's line; the button only opens the chat (2026-12-19: no one
    // would press *Answer and continue*, and *Answer Mila* meant nothing).
    if ( row.kind === 'plan' || row.kind === 'failed' )
        return { label: 'Open the chat', action: 'open-conversation', identifier: row.item.id };

    if ( row.item.finish === 'length' )
        return { label: 'Ask Mila to finish', action: 'finish-reply', identifier: row.item.id };

    return { label: 'Open the chat', action: 'open-conversation', identifier: row.item.id };
}

/** A chat's offers, as the session keeps them on its calls. */
function offersOf( item )
{
    return Array.isArray( item.offers ) ? item.offers : [];
}

/**
 * The projects Mila made on the person's yes (4.3, 5.4), newest first, while each can still be undone. Nothing waits
 * on the overview: an offer a chat stored before 2026-11-28 still holds open is not drawn.
 */
export function suggestions( state )
{
    const rows = [];

    for ( const item of chatsNewestFirst( state ) )
    {
        for ( const offer of offersOf( item ) )
        {
            const made = offer.kind === 'project' && offer.state === 'accepted'
                ? state.projects.find( ( project ) => project.id === offer.project ) : undefined;

            if ( made !== undefined && made.undo === true )
                rows.push( { kind: 'made', item, offer, project: made } );
        }
    }

    const when = ( row ) => row.offer.time ?? '';

    return rows.sort( ( left, right ) => ( when( left ) < when( right ) ? 1 : when( left ) > when( right ) ? -1 : 0 ) );
}

/**
 * The workspace overview (4.3): how many chats there are and the newest, what is waiting on the person, the most
 * recent projects, and the most recent chats. A chat is a session in no project; a project's are its sessions, counted
 * and listed with it (MilaVision 1.1; 2026-12-01: not two things -- a chat, and a session in a project).
 */
export function workspaceOverview( state )
{
    const loose = chatsNewestFirst( state ).filter( ( item ) => !inProject( item ) );
    const projects = projectSummaries( state );

    return {
        chatCount: loose.length,
        newest: loose.length > 0 ? loose[ 0 ] : null,
        waiting: needsYou( state ),
        instructed: suggestedInstructions( state ),
        brokenApps: brokenApps( state ),
        noticed: changedOnDisk( state ),
        suggested: suggestions( state ),
        projects,
        activeCount: projects.filter( ( summary ) => summary.state === 'active' ).length,
        waitingProjects: projects.filter( ( summary ) => summary.state === 'waiting' ),
        recentProjects: projects.slice( 0, overviewProjects ),
        chats: loose.slice( 0, overviewChats )
    };
}

/** The project the person is in: the one shown, or the open chat's (4.1). */
export function projectHere( state )
{
    if ( state.place === 'project' )
        return state.projectId ?? null;

    // A project shown from the explorer of the project holding it leaves that explorer beside it.
    if ( state.place === 'preview' )
        return state.projects.some( ( project ) => project.id === state.previewFrom ) ? state.previewFrom : null;

    if ( state.place !== 'chat' )
        return null;

    // A chat asked for is the place already, though the one before it is still loaded (2026-12-01: the Navigator
    // showed the chat being left while the next one loaded).
    if ( state.opening !== null && state.opening !== undefined )
        return state.conversations.find( ( item ) => item.id === state.opening )?.project ?? null;

    const project = projectOfChat( state, currentChat( state ) ) ?? openChatProject( state );

    return project === null ? null : project.id;
}

/**
 * The files Mila wrote in a project's chats, each path once at its latest write, the most recent first: what the
 * Project Explorer marks as Mila's (AssistantProjects.md 4.1).
 */
export function projectFiles( state, projectId )
{
    const seen = new Set();

    return madeInProject( state, projectId ).filter( ( entry ) =>
    {
        if ( entry.kind !== 'file' || seen.has( entry.path ) )
            return false;

        seen.add( entry.path );

        return true;
    } );
}

// ---- Projects (AssistantInterface.md 4.4, 4.5) --------------------------------------------------

const overviewProjects = 3;
const pulseDays = 14;

function inProject( item )
{
    return typeof item.project === 'string' && item.project.length > 0;
}

/** A stored project's name as it is now, or null for none or one deleted. */
export function projectName( state, projectId )
{
    if ( typeof projectId !== 'string' )
        return null;

    const project = state.projects.find( ( candidate ) => candidate.id === projectId );

    return project === undefined ? null : project.name;
}

/** The project in focus, or null. */
export function currentProject( state )
{
    return state.projects.find( ( project ) => project.id === state.projectId ) ?? null;
}

/** The project the Workspace Explorer selected and the pane previews, or null (AssistantWorkspaceNodes.md 5.1). */
export function previewedProject( state )
{
    if ( state.place !== 'preview' )
        return null;

    return state.projects.find( ( project ) => project.id === state.previewId ) ?? null;
}

/**
 * The project that holds the project @p id, or null for one in the Workspace; a `within` naming no stored project is
 * the Workspace, as the session reads it (AssistantWorkspaceNodes.md 5).
 */
export function projectHolder( state, id )
{
    const within = state.projects.find( ( project ) => project.id === id )?.within ?? null;

    return typeof within === 'string' ? state.projects.find( ( project ) => project.id === within ) ?? null : null;
}

/** The projects the project @p id holds directly, in the order of the list; null for the Workspace's own. */
export function projectsWithin( state, id )
{
    return state.projects.filter( ( project ) => ( projectHolder( state, project.id )?.id ?? null ) === id );
}

/** The projects @p id may be placed within: every one but itself and those it holds, at any depth. */
export function placesForProject( state, id )
{
    const held = new Set( [ id ] );
    let grew = true;

    while ( grew )
    {
        grew = false;

        for ( const project of state.projects )
        {
            const holder = projectHolder( state, project.id );

            if ( holder !== null && held.has( holder.id ) && !held.has( project.id ) )
            {
                held.add( project.id );
                grew = true;
            }
        }
    }

    return state.projects.filter( ( project ) => !held.has( project.id ) );
}

/** The project a chat is in, or null for one in none or in a project no longer stored. */
export function projectOfChat( state, item )
{
    if ( item === null || !inProject( item ) )
        return null;

    return state.projects.find( ( project ) => project.id === item.project ) ?? null;
}

/** The project the open chat is in, as the session holds it, or null. */
export function openChatProject( state )
{
    const session = shownSession( state );
    const named = session === null ? null : session.project ?? null;

    return named === null ? null : state.projects.find( ( project ) => project.id === named ) ?? null;
}

/**
 * A project's chats, newest first: each chat that talked in the project, as that chat's row with the session's own times,
 * files, plan and summary (AssistantMasterSession.md 4.3), and the chat's id, so a row opens the chat it came from. A chat
 * joins from its first message there. A chat stored in the project, before chats belonged to none, is one whole.
 */
export function projectChats( state, projectId )
{
    const sessions = [];

    for ( const item of state.conversations )
    {
        if ( item.project === projectId )
        {
            sessions.push( item );

            continue;
        }

        const session = Array.isArray( item.sessions ) ? item.sessions.find( ( candidate ) => candidate?.project === projectId ) : undefined;

        if ( session !== undefined )
            sessions.push( sessionRow( item, session ) );
    }

    return sessions.sort( compareUpdatedDescending );
}

/** A chat's work in one project as a row of the project's: Mila's summary, else what its records prove. */
function sessionRow( item, session )
{
    const wrote = Array.isArray( session.wrote ) ? session.wrote : [];
    const summary = typeof session.summary === 'string' && session.summary.length > 0 ? session.summary : null;

    return { ...item, project: session.project, created: session.started ?? item.created, updated: session.updated ?? item.updated,
        wrote, progress: session.progress ?? null, plan: session.progress ? session.plan ?? item.plan : null, offers: [], sent: [],
        reply_start: summary ?? sessionRecords( wrote.length, session.commands ?? 0, session.app === true ), summary };
}

/** What a session's records prove, in a line: files written, commands run, the app written. */
export function sessionRecords( files, commands, app )
{
    const parts = [];

    if ( files > 0 )
        parts.push( files === 1 ? 'Wrote 1 file' : 'Wrote ' + files + ' files' );

    if ( commands > 0 )
        parts.push( ( parts.length === 0 ? 'Ran ' : 'ran ' ) + ( commands === 1 ? '1 command' : commands + ' commands' ) );

    if ( app )
        parts.push( parts.length === 0 ? 'Wrote the app' : 'wrote the app' );

    return parts.length === 0 ? 'Made a plan' : parts.join( ', ' );
}

/** The events that name a project, as where it went or where a chat came from; newest first, as the session sends. */
export function projectEvents( state, projectId )
{
    return state.events.filter( ( event ) => event.project === projectId || event.from === projectId );
}

/**
 * A project's state (4.1), from its chats' records: waiting on the person when one of them needs them (4.3), its app
 * could not be drawn or Mila suggested instructions for it, active while a reply is being written in one, quiet otherwise.
 */
export function projectState( state, projectId )
{
    const chats = projectChats( state, projectId );

    const waiting = appFailed( state, projectId ) || suggestedInstructions( state ).some( ( project ) => project.id === projectId )
        || needsYou( state ).some( ( row ) => row.item.project === projectId );

    if ( waiting )
        return 'waiting';

    const active = activeChatId( state );
    const replying = isBusy( state ) && ( state.session.project === projectId || chats.some( ( item ) => item.id === active ) );

    return replying ? 'active' : 'quiet';
}

/**
 * A project's state where the projects it holds are not shown beside it: waiting when it or any project within it, at
 * any depth, waits on the person, so folding a project never hides what waits.
 */
export function projectStateHolding( state, projectId )
{
    const own = projectState( state, projectId );

    if ( own === 'waiting' )
        return own;

    const seen = new Set( [ projectId ] );
    const pending = [ projectId ];

    while ( pending.length > 0 )
    {
        for ( const inner of projectsWithin( state, pending.pop() ) )
        {
            if ( seen.has( inner.id ) )
                continue;

            if ( projectState( state, inner.id ) === 'waiting' )
                return 'waiting';

            seen.add( inner.id );
            pending.push( inner.id );
        }
    }

    return own;
}

/** The count of days, oldest first, ending today: each a count of the project's chats changed and events that day. */
function pulseOf( chats, events, now )
{
    const today = startOfDay( now );
    const day = 24 * 60 * 60 * 1000;
    const counts = new Array( pulseDays ).fill( 0 );
    const count = ( time ) =>
    {
        const index = pulseDays - 1 - Math.round( ( today - startOfDay( new Date( time ) ) ) / day );

        if ( index >= 0 && index < pulseDays )
            counts[ index ] += 1;
    };

    for ( const item of chats )
        count( item.updated );

    for ( const event of events )
        count( event.time );

    return counts;
}

/**
 * Every project with what its pages show of it: its state, its chats, what Mila wrote in them, when it last
 * changed (itself or one of its chats), its latest event and its last fourteen days. The most recently changed first.
 */
export function projectSummaries( state, now = new Date() )
{
    const summaries = state.projects.map( ( project ) =>
    {
        const chats = projectChats( state, project.id );
        const events = projectEvents( state, project.id );
        const changes = [ project.updated, ...chats.map( ( item ) => item.updated ) ].filter( Boolean );
        const updated = changes.reduce( ( latest, time ) => ( time > latest ? time : latest ), project.created ?? '' );
        const made = chats.reduce( ( total, item ) => total + filesOf( item ).length, 0 );

        return {
            project,
            state: projectState( state, project.id ),
            chats,
            made,
            updated,
            latest: events.length > 0 ? events[ 0 ] : null,
            pulse: pulseOf( chats, events, now )
        };
    } );

    return summaries.sort( ( left, right ) => ( left.updated < right.updated ? 1 : left.updated > right.updated ? -1 : 0 ) );
}

export const projectFilters = [ 'all', 'waiting', 'active', 'quiet' ];

/** All projects (4.4): with words typed, those whose name or purpose holds each; by filter, and by sort. */
export function matchingProjects( state, query, filter, sort )
{
    const words = wordsOf( query );
    let shown = projectSummaries( state );

    if ( words.length > 0 )
        shown = shown.filter( ( summary ) => holdsEvery( summary.project.name + ' ' + ( summary.project.purpose ?? '' ), words ) );

    if ( filter !== 'all' )
        shown = shown.filter( ( summary ) => summary.state === filter );

    if ( sort === 'name' )
        shown = shown.slice().sort( ( left, right ) => left.project.name.localeCompare( right.project.name ) );

    return shown;
}

/** The Chats list (4.6): the chats, each a session in no project, newest first, with words typed those holding each. */
export function listedChats( state, query )
{
    // The current chat first, then the earlier ones, newest first (AssistantMasterSession.md 7).
    const current = activeChatId( state );
    const chats = matchingChats( state, query ).filter( ( item ) => !inProject( item ) );

    return [ ...chats.filter( ( item ) => item.id === current ), ...chats.filter( ( item ) => item.id !== current ) ];
}

function wordsOf( query )
{
    return query.toLowerCase().split( /\s+/ ).filter( ( word ) => word.length > 0 );
}

function holdsEvery( text, words )
{
    const lower = text.toLowerCase();

    return words.every( ( word ) => lower.includes( word ) );
}

/** All chats (4.6), newest first: with words typed, those whose title or start of Mila's last reply holds each. */
export function matchingChats( state, query )
{
    const words = wordsOf( query );
    const chats = chatsNewestFirst( state );

    if ( words.length === 0 )
        return chats;

    return chats.filter( ( item ) => holdsEvery( item.title + ' ' + ( item.reply_start ?? '' ), words ) );
}

/**
 * Search (4.11): the projects whose name holds every word, then the chats whose title does, then the files Mila wrote
 * whose path does, each file once at its latest chat. Nothing typed lists the most recent chats.
 */
export function searchResults( state, query )
{
    const words = wordsOf( query );
    const chats = chatsNewestFirst( state );
    const results = [];
    const seen = new Set();

    // Projects first (4.11), when words are typed.
    if ( words.length > 0 )
    {
        for ( const summary of projectSummaries( state ) )
        {
            if ( holdsEvery( summary.project.name, words ) )
                results.push( { kind: 'project', project: summary.project } );
        }
    }

    for ( const item of chats )
    {
        if ( words.length === 0 || holdsEvery( item.title, words ) )
            results.push( { kind: 'chat', item } );
    }

    if ( words.length > 0 )
    {
        for ( const item of chats )
        {
            const wrote = Array.isArray( item.wrote ) ? item.wrote.slice().reverse() : [];

            for ( const file of wrote )
            {
                const key = ( item.folder ?? '' ) + '\u0000' + file.path;

                if ( seen.has( key ) || !holdsEvery( file.path, words ) )
                    continue;

                seen.add( key );
                results.push( { kind: 'file', path: file.path, disk: file.disk ?? null, item } );
            }
        }
    }

    return results.slice( 0, searchLimit );
}

export const activityKinds = [ 'all', 'project', 'chat', 'file', 'plan', 'sent' ];

/**
 * What Mila can reach (4.12): each project's folder, a source of its own at the project's access (10); each folder
 * a chat holds of its own, the open chat's first with the access it has now, since a chat opened again starts
 * read-only; and what the person allowed for the open chat. A chat holding its project's folder is listed under the
 * project, which is where the folder is removed.
 */
export function reachOverview( state )
{
    const session = state.session;
    const openFolder = session === null ? null : session.folder ?? null;
    const openFromProject = session !== null && session.folder_from_project === true;
    const folders = [];
    const projectFolders = [];

    for ( const project of state.projects )
    {
        // A project of sessions alone has its folder, but Mila does not reach it until a session asks (10.1).
        if ( project.root !== null && typeof project.root === 'object' && project.root.files !== false )
            projectFolders.push( { project, path: project.root.path, changes: project.root.access === 'read_write' } );
    }

    if ( openFolder !== null && !openFromProject )
    {
        const chat = currentChat( state );

        folders.push( { id: state.conversationId, path: openFolder, title: chat === null ? 'New chat' : chat.title,
            changes: session.folder_access === 'read_write' } );
    }

    for ( const item of state.conversations )
    {
        if ( item.folder && item.id !== state.conversationId && item.folder_from_project !== true )
            folders.push( { id: item.id, path: item.folder, title: item.title, changes: false } );
    }

    return {
        projectFolders,
        folders,
        allowed: session === null ? [] : session.allowed_for_chat ?? [],
        webSearch: session !== null && session.web_search === true,
        commands: session !== null && session.run_commands === true
    };
}

/**
 * Activity (4.8), from what the store says of each chat: when it was started, what left the computer from it, each
 * file Mila wrote at its last write, and how far its plan came as of the chat's last
 * change, since the store keeps no time for that. Newest first, by the viewer's local day; `kind` keeps one kind, or
 * `'all'`.
 */
export function activityDays( state, kind )
{
    const events = [];

    for ( const item of state.conversations )
    {
        const started = item.created ? item.created : item.updated;

        events.push( { kind: 'chat', who: 'you', time: started, item } );

        // A file written before calls kept a time is shown with the others like it, at the chat's last change.
        const untimed = filesOf( item ).filter( ( file ) => typeof file.time !== 'string' );

        if ( untimed.length > 0 )
            events.push( { kind: 'file', who: 'mila', time: item.updated, item, files: untimed } );

        for ( const file of filesOf( item ) )
        {
            if ( typeof file.time === 'string' )
                events.push( { kind: 'file', who: 'mila', time: file.time, item, files: [ file ], file } );
        }

        if ( item.progress )
            events.push( { kind: 'plan', who: 'mila', time: item.updated, item } );

        for ( const sent of Array.isArray( item.sent ) ? item.sent : [] )
            events.push( { kind: 'sent', who: sent.kind === 'link' ? 'you' : 'mila', time: sent.time ?? item.updated, item, sent } );
    }

    // The session's own events (8): projects made, changed and deleted, and chats moved between them.
    for ( const recorded of state.events )
    {
        const item = typeof recorded.conversation === 'string'
            ? state.conversations.find( ( chat ) => chat.id === recorded.conversation ) ?? null : null;

        events.push( { kind: 'project', who: recorded.who === 'mila' ? 'mila' : 'you', time: recorded.time, item, recorded,
            project: recorded.project ?? null, to: projectName( state, recorded.project ), from: projectName( state, recorded.from ) } );
    }

    const kept = kind === 'all' ? events : events.filter( ( event ) => event.kind === kind );
    const order = { sent: 0, project: 1, plan: 2, file: 3, chat: 4 };

    kept.sort( ( left, right ) => new Date( right.time ).getTime() - new Date( left.time ).getTime() || order[ left.kind ] - order[ right.kind ] );

    const days = [];

    for ( const event of kept )
    {
        const day = startOfDay( new Date( event.time ) );
        const last = days.length > 0 ? days[ days.length - 1 ] : null;

        if ( last !== null && last.day === day )
            last.events.push( event );
        else
            days.push( { day, events: [ event ] } );
    }

    return days;
}

/**
 * What the Mila bar does with what is typed (5.1, 5.3): reply in the chat shown, and anywhere else go on with the
 * conversation. The person has one conversation, and where they write is its focus, never a switch
 * (AssistantMasterSession.md 4.2); only the setup's chat, once ended, hands off to a new one (AssistantOnboarding.md 4.4).
 */
export function barMode( state )
{
    if ( chatEnded( state ) )
        return 'start';

    return state.place === 'chat' ? 'reply' : 'continue';
}

/** Where the conversation's last message was written: its focus's project id, or null for the Workspace. */
export function conversationHome( state )
{
    const shown = shownSession( state );

    return shown === null ? null : shown.project ?? null;
}

/**
 * Whether the main area shows the conversation over the place: once the person sends or Mila replies, wherever they are,
 * until they fold it back to the place (AssistantMasterSession.md 7). A chat opened from a list has the pane to itself.
 */
export function conversationShowsExchange( state )
{
    return state.raised && state.transcript.length > 0 && state.barOwned && state.place !== 'chat';
}

/**
 * Work going on in the conversation while it is folded, said in the input as a word (AssistantMasterSession.md 7):
 * `status` is `working` while a reply runs, `waiting` while it waits on the person, `replied` once a reply ended while
 * the conversation was folded. Null at rest, in a chat, and while the conversation shows.
 */
export function otherChat( state )
{
    if ( state.place === 'chat' || state.session === null || state.transcript.length === 0 || conversationShowsExchange( state ) )
        return null;

    const busy = isBusy( state ) && state.viewing === null;
    const chat = describeChat( state, currentChat( state ), state.conversationId, conversationHome( state ), busy && state.barOwned );

    return chat.status === null ? null : chat;
}

function describeChat( state, item, id, project, working )
{
    const where = projectName( state, project );
    const asking = working && waitingOnACard( state.transcript );
    const waiting = asking || ( !working && item !== null && needsYou( state ).some( ( row ) => row.item.id === item.id ) );
    const status = waiting ? 'waiting' : working ? 'working' : id !== null && id === state.replied ? 'replied' : null;

    // An unnamed chat is a new chat, as the lists call it: *Mila* here would read as Mila herself.
    return { id, title: item !== null && item.named !== false ? item.title : 'New chat', where: where ?? 'Workspace',
        project: where === null ? null : project, status };
}

/** Whether the latest reply waits on the person's answer to a card. */
function waitingOnACard( transcript )
{
    const last = transcript.length > 0 ? transcript[ transcript.length - 1 ] : null;

    return last !== null && last.kind === 'assistant'
        && last.blocks.some( ( block ) => block.kind === 'tool' && Array.isArray( block.choices ) && block.choices.length > 0 );
}

/** Whether the chat shown is the setup's, ended with the setup, which hands off to a new chat (AssistantOnboarding.md 4.4). */
export function chatEnded( state )
{
    const shown = shownSession( state );

    return shown !== null && shown.ended === true;
}

/** The project in focus whose app the session has not been asked for, or null. */
export function projectAppToAsk( state )
{
    // A project shown by a click is asked about too, so its page can offer its app.
    const shown = state.place === 'project' ? state.projectId : state.place === 'preview' ? state.previewId : null;

    if ( shown === null || shown === undefined || state.apps[ shown ] !== undefined )
        return null;

    return shown;
}

/** The focused project's app, `{name, html, kit}`, or null when it has none or none is known yet. */
export function projectApp( state )
{
    if ( state.place !== 'project' || state.projectId === null )
        return null;

    const app = state.apps[ state.projectId ];

    return app !== null && typeof app === 'object' ? app : null;
}

/** What the app of project @p projectId last told Mila the person sees, `{text, structured}`, or null. */
export function lastAppView( state, projectId )
{
    return state.appViews?.[ projectId ] ?? null;
}

/** The app the pane shows, when the person is in a project that has one and has not turned to its page. */
export function shownApp( state )
{
    return state.appShown ? projectApp( state ) : null;
}

/**
 * The project a chat begun from the bar here belongs to: the project the pane shows, its page or its summary from the
 * Workspace Explorer, or none (2026-12-13: a project is never opened).
 */
export function barProject( state )
{
    if ( state.place === 'preview' )
        return state.projects.some( ( project ) => project.id === state.previewId ) ? state.previewId : null;

    return state.place === 'project' ? state.projectId : null;
}

/**
 * The project @p text names, recognised by the input and never by the model (AssistantMasterSession.md 4.2): a stored
 * project's whole name, any case, standing as words of its own. The first named wins, and of two that start together the
 * longer, so *Frogs Book* is not taken for *Frogs*. Null when none is named.
 */
export function projectNamedIn( state, text )
{
    if ( typeof text !== 'string' || text.length === 0 )
        return null;

    const lower = text.toLowerCase();
    let found = null;

    for ( const project of state.projects )
    {
        const name = typeof project.name === 'string' ? project.name.trim().toLowerCase() : '';

        if ( name.length === 0 )
            continue;

        for ( let at = lower.indexOf( name ); at >= 0; at = lower.indexOf( name, at + 1 ) )
        {
            const before = at === 0 ? '' : lower[ at - 1 ];
            const after = at + name.length >= lower.length ? '' : lower[ at + name.length ];

            if ( isWordCharacter( before ) || isWordCharacter( after ) )
                continue;

            if ( found === null || at < found.at || ( at === found.at && name.length > found.length ) )
                found = { id: project.id, at, length: name.length };

            break;
        }
    }

    return found === null ? null : found.id;
}

function isWordCharacter( character )
{
    return character.length > 0 && /[\p{L}\p{N}_]/u.test( character );
}

/**
 * Where Mila looks for a message: the project its text names, unless the person set that chip aside, else the place
 * they write in (AssistantMasterSession.md 4.2). Null for the Workspace.
 */
export function messageFocus( state, text, setAside = null )
{
    const named = projectNamedIn( state, text );

    return named !== null && named !== setAside ? named : barProject( state );
}

// ---- The Project Explorer (AssistantProjects.md 4) ------------------------------------------------

/**
 * The run of a project's program with a window going beside Mila, shown with End on its row; undefined while none
 * runs (Apps/Assistant/AssistantWindowPrograms.md 5). `key` is the explorer root's, `path` the program's in it.
 */
export function windowRunOf( state, key, path )
{
    return ( state.windowRuns ?? [] ).find( ( run ) => 'project:' + run.project === key && run.path === path );
}

/**
 * The run of a program a chat's run_program opened, while it goes on beside Mila: End shows on its call's line, since
 * the reply no longer waits for it (Apps/Assistant/AssistantWindowPrograms.md 3). Undefined while none runs.
 */
export function chatWindowRunOf( state, chat, path )
{
    return ( state.windowRuns ?? [] ).find( ( run ) => run.chat === chat && run.chat !== '' && run.path === path );
}

/** The root a tree message is about: `project:<id>`. */
export function treeKey( message )
{
    return typeof message.project === 'string' && message.project.length > 0 ? 'project:' + message.project : null;
}

/**
 * The person's git status of a root as the session read it. A root that is not their repository, or whose status could
 * not be read, holds no marks; only the root shown is held.
 */
function reduceGitStatusListed( state, message )
{
    const key = treeKey( message );

    if ( key === null )
        return state;

    const files = {};
    const repository = message.repository === true;

    if ( repository && message.files !== null && typeof message.files === 'object' )
    {
        for ( const [ path, status ] of Object.entries( message.files ) )
        {
            if ( status === 'modified' || status === 'new' )
                files[ path.toLowerCase() ] = status;
        }
    }

    return { ...state, gitStatus: { key, repository, files } };
}

/**
 * The person's git status of @p path under the root shown as @p key: `modified`, `new`, or null for a file unchanged,
 * a root that is not their repository, or a status not yet read (AssistantProjects.md 4.1).
 */
export function gitStatusOf( state, key, path )
{
    const held = state.gitStatus;

    if ( held === null || held.key !== key || !held.repository )
        return null;

    return Object.hasOwn( held.files, path.toLowerCase() ) ? held.files[ path.toLowerCase() ] : null;
}

/** A tree held for @p key, or a fresh one when what the page held was another root's. */
function treeFor( state, key )
{
    return state.tree !== null && state.tree.key === key ? state.tree : { key, folders: {}, changed: { serial: 0, paths: [] }, done: null };
}

/**
 * One folder's entries as listed: a first page replaces what was held, a later one joins it. Another root's listing
 * replaces the tree, so only the root shown is held.
 */
function reduceTreeListed( state, message )
{
    const key = treeKey( message );

    if ( key === null || typeof message.path !== 'string' )
        return state;

    const tree = treeFor( state, key );
    const held = tree.folders[ message.path ];
    const page = Array.isArray( message.entries ) ? message.entries : [];
    const start = Number.isInteger( message.start ) ? message.start : 0;
    const ignored = message.ignored === true;
    const entries = start > 0 && held !== undefined && held.ignored === ignored ? [ ...held.entries.slice( 0, start ), ...page ] : page;
    const listed = { entries, total: Number.isInteger( message.total ) ? message.total : entries.length, ignored,
        problem: typeof message.problem === 'string' ? message.problem : null };

    return { ...state, tree: { ...tree, folders: { ...tree.folders, [ message.path ]: listed } } };
}

/** Folders that changed on disk while the tree is shown; the explorer reads again those it has open. */
function reduceTreeChanged( state, message )
{
    const key = treeKey( message );

    if ( key === null || state.tree === null || state.tree.key !== key || !Array.isArray( message.paths ) )
        return state;

    const changed = { serial: state.tree.changed.serial + 1, paths: message.paths.filter( ( path ) => typeof path === 'string' ) };

    return { ...state, tree: { ...state.tree, changed } };
}

/** What the person's change in the explorer came to: done, or why not. */
function reduceFileDone( state, message )
{
    const key = treeKey( message );

    if ( key === null )
        return state;

    const tree = treeFor( state, key );
    const problem = typeof message.problem === 'string' && message.problem.length > 0 ? message.problem : null;

    return { ...state, tree: { ...tree, done: { action: message.action, path: message.path ?? '', name: message.name ?? '', problem } } };
}

/**
 * The root the Project Explorer shows (AssistantProjects.md 4.1): the folder of the project of the place shown, a
 * project's page or a chat in it. `request` is what the session's tree messages name it by. Null outside a project,
 * where the explorer is not shown, a chat's own folder included (walk 17, 2026-11-29).
 */
export function explorerRoot( state )
{
    const here = projectHere( state );
    const project = here === null ? undefined : state.projects.find( ( candidate ) => candidate.id === here );

    if ( project === undefined || project.root === null || typeof project.root !== 'object' )
        return null;

    return { key: 'project:' + project.id, request: { project: project.id }, project: project.id, name: project.name,
        path: project.root.path, access: project.root.access === 'read' ? 'read' : 'read_write' };
}

/**
 * A path a call wrote, as the root's own relative path with `/` between its parts, or null for one outside the root.
 * A relative path is the root's already, since a chat's file tools work in its folder.
 */
export function pathInRoot( root, written )
{
    if ( typeof written !== 'string' || written.length === 0 )
        return null;

    const base = root.replace( /\\/g, '/' ).replace( /\/+$/, '' );
    let path = written.replace( /\\/g, '/' );

    if ( /^([a-zA-Z]:)?\//.test( path ) )
    {
        if ( !path.toLowerCase().startsWith( base.toLowerCase() + '/' ) )
            return null;

        path = path.slice( base.length + 1 );
    }

    path = path.replace( /^(\.\/)+/, '' ).replace( /\/+$/, '' );

    return path.length === 0 || path.split( '/' ).includes( '..' ) ? null : path;
}

/**
 * The files Mila wrote under the explorer's root, by their relative path in lower case: each the chat that wrote it last
 * and the path as written, which opens it in the main view (AssistantProjects.md 4.1).
 */
export function milaFilesInRoot( state, root )
{
    const written = new Map();

    if ( root === null )
        return written;

    const files = root.project !== null ? projectFiles( state, root.project )
        : madeIn( currentChat( state ) ?? { wrote: [] } ).filter( ( entry ) => entry.kind === 'file' );

    for ( const entry of files )
    {
        const path = pathInRoot( root.path, entry.path );

        if ( path !== null && !written.has( path.toLowerCase() ) )
            written.set( path.toLowerCase(), { conversation: entry.item.id, path: entry.path } );
    }

    return written;
}
