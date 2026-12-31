// A mock of the session process: it answers MilaAssistant.md section 4.2's requests with section
// 4.1's events, as the session would, and plays a scenario's scripted reply for each turn. No DOM
// and no timers of its own -- the host passes a clock -- so one implementation serves the page in
// a browser, a Node wrapper on stdio, and node --test.

import { describeCreation, findModel as findFixture, mockLicense, models as fixtureModels, seedConversations, seedMade, seedProjects, seedRunningProject, onboardingModel, summarizeConversation } from './fixtures.js';
import { runningApp, runningRecords, runningTools } from './apps/running.js';
import { answerDataTool } from './data-tools.js';

// As the session's: only Mila or the person names a chat, which is a new chat until one does (MilaAssistant.md 6.3).
// A conversation's title until it is named, in a project or none.
const unnamedTitle = () => 'New chat';
import { findScenario } from './scenarios.js';
import { callWithOffer } from './offers.js';

const streamId = 'stream-1';
const mockFolder = 'C:\\Users\\you\\Projects\\calc';

// What the setup has to accomplish, as Assistant.SetupSteps names it.
const setupTitles = [ 'What to call you' ];

/**
 * @param options.scenario The scenario's number (section 5).
 * @param options.emit Called with each event, a plain object.
 * @param options.schedule Calls a function after a delay in milliseconds; returns a handle.
 * @param options.cancel Cancels a handle from schedule.
 * @param options.now Milliseconds since the epoch.
 * @param options.log Optional; given a line for the log, such as an ignored request.
 */
export function createMockSession( options )
{
    const scenario = findScenario( options.scenario );
    // The onboarding model is published only where a scenario names it (AssistantOnboarding.md 4.4).
    const models = scenario.onboarding === undefined ? fixtureModels : [ ...fixtureModels, onboardingModel ];
    const findModel = ( name ) => findFixture( name ) ?? ( scenario.onboarding !== undefined && name.toLowerCase() === onboardingModel.name ? onboardingModel : null );
    let interviewBegun = false;
    // The mock's programs with a window running beside Mila, by run (Apps/Assistant/AssistantWindowPrograms.md 5).
    const windowRuns = new Map();
    let nextWindowRun = 1;
    let onboardingAsked = false;
    let interviewFinished = false;
    // A person returning part way through the interview agreed to the download and went through the panes on an
    // earlier launch, which the session reads from its settings (AssistantOnboarding.md 4.4).
    let downloadAgreed = scenario.panesGoneThrough === true;
    let panesDone = scenario.panesGoneThrough === true;
    // As the session's (AssistantOnboarding.md 4.4, rounds 11 and 13): the setup's chat and the steps kept with it.
    let setupConversation = null;
    let setupSteps = null;
    // What Mila calls the person, as the session's settings hold it, and what it knows of them, as its record holds it
    // (AssistantPersonRecord.md 2): entries oldest first, shown newest first.
    const person = { person_name: '' };
    const personRecord = [];
    let personSerial = 0;

    function keepAboutPerson( text, kind, from, by, hadRead = [] )
    {
        const line = typeof text === 'string' ? text.trim().replace( /\s+/g, ' ' ) : '';

        if ( line.length === 0 || line.length > 300 || ( kind !== 'said' && kind !== 'inferred' ) )
            return false;

        if ( !personRecord.some( ( entry ) => entry.text.toLowerCase() === line.toLowerCase() ) )
        {
            personSerial += 1;
            personRecord.push( { id: `person-mock-${ personSerial }`, text: line, kind, from, by,
                time: new Date( options.now() ).toISOString().slice( 0, 19 ) + 'Z', state: hadRead.length > 0 ? 'waiting' : 'kept',
                ...( hadRead.length > 0 ? { had_read: hadRead } : {} ) } );
        }

        return true;
    }
    const startModel = scenario.model === null ? null : findModel( scenario.model );
    const startTime = options.now();
    const seeds = seedConversations( startTime );
    const conversations = new Map();
    // The models on this computer: every fixture, unless the scenario starts with fewer or none.
    const everyModel = models.map( ( model ) => model.name );
    const installed = new Set( scenario.installed === undefined ? everyModel : scenario.installed );
    let publishedListed = false;

    // As the session's: until the licence is accepted nothing is installed, loaded or answered, and the remembered
    // model opens once it is.
    let licenseAccepted = scenario.licenseAccepted !== false;

    for ( const seed of seeds )
        conversations.set( seed.id, seed );

    // A person who quit part way through the interview left its chat stored, Mila's opening words its first message.
    if ( typeof scenario.interviewStored === 'string' )
    {
        const stamp = new Date( startTime - 60 * 1000 ).toISOString();

        interviewBegun = true;
        setupConversation = 'conversation-setup';
        setupSteps = setupTitles.map( ( objective ) => ( { objective, status: 'pending', said: '' } ) );
        conversations.set( setupConversation, {
            id: setupConversation,
            title: 'Greetings',
            named: true,
            model: scenario.onboarding,
            folder: null,
            project: null,
            folderFromProject: false,
            created: stamp,
            updated: stamp,
            setup: setupSteps.map( ( step ) => ( { ...step } ) ),
            messages: [ { role: 'assistant', content: scenario.interviewStored, thought: null, tool_calls: null, attachments: null, stats: null } ]
        } );
    }

    // A scenario with projects (AssistantInterface.md phase 4) gathers some of the seeded chats into them.
    const projects = new Map();
    const events = [];
    let nextProjectNumber = 1;

    if ( scenario.projects === true )
    {
        const seeded = seedProjects( startTime );

        for ( const project of seeded.projects )
            projects.set( project.id, project );

        for ( const [ conversationId, projectId ] of seeded.placements )
        {
            const conversation = conversations.get( conversationId );

            if ( conversation !== undefined )
                conversation.project = projectId;
        }

        events.push( ...seeded.events );
        nextProjectNumber = seeded.projects.length + 1;
    }

    // A scenario of a project's app (AssistantProjectApps.md 12, steps 1 to 3) adds Running, the app Mila wrote for it
    // with the kit, and the records it reads through the data tools its app.json names.
    const apps = new Map();
    const appData = new Map();

    if ( scenario.apps === true )
    {
        const running = seedRunningProject( startTime );

        projects.set( running.project.id, running.project );
        events.push( running.event );
        events.sort( ( left, right ) => ( left.time < right.time ? -1 : 1 ) );
        apps.set( running.project.id, { name: 'Running', html: runningApp(), kit: 1 } );
        appData.set( running.project.id, { name: 'Running', records: runningRecords( startTime ), tools: runningTools } );
        nextProjectNumber = nextProjectNumber + 1;
    }

    // A scenario of what Mila understands (phase 7) gives some projects their notes.
    if ( typeof scenario.seedNotes === 'function' )
        scenario.seedNotes( projects, startTime, seeds );

    // A scenario of what Mila made (phase 8) gives the seeded chats' writes their records, and the files their text.
    const files = scenario.made === true ? seedMade( seeds, startTime ) : {};

    const session = {
        model: licenseAccepted ? startModel : null,
        noModelReason: null,
        loading: null,
        contextLength: startModel === null ? 0 : startModel.context_length,
        contextAutomatic: true,
        thinking: true,
        effort: null,
        detail: 'thoughts',
        sampling: {},
        busy: false,
        conversationId: null,
        // As the session's: the chat on hold, the one set aside when the person began or went back to another.
        project: null,
        folder: null,
        folderAccess: 'read',
        folderFromProject: false,
        webSearch: false,
        history: [],
        nextConversationNumber: seeds.length + 1,
        nextTurnNumber: 1
    };

    const attachments = new Map();
    const allowedTools = new Set();
    let pending = null;
    let reply = null;

    function emit( message )
    {
        const versioned = { v: 1, ...message };
        options.emit( versioned );
    }

    function thinkingValue()
    {
        if ( session.model === null || !session.model.thinking_capable || !session.thinking )
            return 'off';

        return session.model.effort_levels !== null ? effortInEffect() : 'on';
    }

    // The level chosen where the model's template lists it, or the template's own default.
    function effortInEffect()
    {
        const levels = session.model.effort_levels;

        return levels.includes( session.effort ) ? session.effort : session.model.effort_default;
    }

    function samplingState()
    {
        const state = {};

        if ( session.model === null )
            return state;

        for ( const key of Object.keys( session.model.sampling ) )
            state[ key ] = samplingEntry( key );

        return state;
    }

    function samplingEntry( key )
    {
        const chosen = Object.hasOwn( session.sampling, key );
        const value = chosen ? session.sampling[ key ] : session.model.sampling[ key ];

        return { value, is_model_default: !chosen };
    }

    function emitState()
    {
        const model = session.model;
        const stream = { stream_id: streamId, parent_stream_id: null, conversation_id: session.conversationId, busy: session.busy };

        const state = {
            type: 'session.state',
            model: model === null ? null : model.name,
            loading: session.loading,
            no_model_reason: session.noModelReason,
            context_length: session.contextLength,
            context_automatic: session.contextAutomatic,
            // Plausible, not counted: the tools and prompt, then a share of the context per conversation.
            context_used: model === null ? null : 1400 + ( session.conversationId === null ? 0 : Math.round( session.contextLength * 0.18 ) ),
            compacts_at: model === null ? null : session.contextLength - 4096,
            thinking_capable: model !== null && model.thinking_capable,
            thinking: thinkingValue(),
            effort: model !== null && model.effort_levels !== null ? effortInEffect() : null,
            effort_levels: model === null ? null : model.effort_levels,
            detail: session.detail,
            sampling: samplingState(),
            modalities: model === null ? [] : model.modalities,
            folder: session.folder,
            folder_access: session.folder === null ? null : session.folderAccess,
            folder_from_project: session.folder !== null && session.folderFromProject,
            project: session.project,
            ended: session.conversationId !== null && typeof conversations.get( session.conversationId )?.ended === 'string',
            allowed_for_chat: [ ...allowedTools ],
            web_search: session.webSearch,
            person_name: person.person_name,
            person_record: [ ...personRecord ].reverse(),
            busy: session.busy,
            license_accepted: licenseAccepted,
            onboarding: scenario.onboarding === undefined ? null : interviewFinished ? 'done' : publishedListed ? 'started' : 'due',
            onboarding_agreed: downloadAgreed,
            panes_done: panesDone,
            setup_conversation: setupConversation,
            whats_new: null,
            streams: [ stream ]
        };

        emit( state );
    }

    function emitLicense()
    {
        const message = { type: 'license', text: mockLicense.text, sha256: mockLicense.sha256, accepted: licenseAccepted, problem: null };

        emit( message );
    }

    function acceptLicense( request )
    {
        if ( request.sha256 !== mockLicense.sha256 )
        {
            emitError( 'The license shown is not the one Mila carries. Close Mila and open it again.', 'license' );
            emitLicense();

            return;
        }

        licenseAccepted = true;
        emitLicense();
        emitState();
        beginInterview();

        if ( startModel !== null && session.model === null && installed.has( startModel.name ) )
            loadModel( { name: startModel.name } );
    }

    /** As the session's: a request the licence holds back says so where it was asked. */
    function heldByLicense( during )
    {
        if ( licenseAccepted )
            return false;

        emitError( 'Accept Mila’s License first. It is shown when Mila starts.', during );

        return true;
    }

    /** As the session's: a project's one plan is with the chat that last worked on it, and no other chat of the project has one. */
    function withProjectPlan( summary, conversation )
    {
        const plan = projects.get( conversation.project )?.plan ?? null;

        if ( plan === null )
            return summary;

        return plan.conversation === conversation.id ? { ...summary, plan: plan.steps, progress: plan.progress } : { ...summary, plan: null, progress: null };
    }

    function conversationItem( conversation )
    {
        return {
            id: conversation.id,
            title: conversation.title,
            created: conversation.created,
            updated: conversation.updated,
            model: conversation.model,
            folder: conversation.folder,
            project: conversation.project ?? null,
            folder_from_project: conversation.folderFromProject === true,
            ended: conversation.ended ?? null,
            named: conversation.named !== false,
            ...withProjectPlan( summarizeConversation( conversation ), conversation )
        };
    }

    /**
     * As the session's: a new folder named for the project in Mila under the documents folder, `<name> 2` and on when
     * a project already has one by that name, held at Read and change (AssistantProjects.md 2.1).
     */
    function proposedRoot( name )
    {
        const parent = 'C:\\Users\\you\\Documents\\Mila\\';
        const taken = new Set( Array.from( projects.values() ).map( ( project ) => project.root?.path ) );
        let path = parent + name;

        for ( let number = 2; taken.has( path ); number = number + 1 )
            path = parent + name + ' ' + number;

        return { path, access: 'read_write', made: true };
    }

    /** As the session's: a project whose made folder needed a number takes it too, `<name> 2` in `<name> 2`. */
    function nameWithRoot( name, root )
    {
        const folder = root.made === true ? root.path.split( '\\' ).pop() : '';
        const number = folder.startsWith( name + ' ' ) ? folder.slice( name.length + 1 ) : '';

        return /^\d+$/.test( number ) ? name + ' ' + number : name;
    }

    /** The open chat holds its project's root, at the project's access, as the session's does. */
    function holdRoot( project )
    {
        if ( project.root === null )
            return;

        session.folder = project.root.path;
        session.folderAccess = project.root.access;
        session.folderFromProject = true;
    }

    /** As the session's: made from a suggestion, nothing changed in it since, and no project made after it. */
    function undoable( project )
    {
        const later = Array.from( projects.values() ).some( ( other ) => other.id !== project.id && other.created > project.created );

        return project.suggested !== undefined && project.changed !== true && !later;
    }

    function emitProjects()
    {
        const items = Array.from( projects.values() ).map( ( project ) =>
        {
            const { changed, ...shown } = project;

            return { ...shown, root: project.root === null ? null : { ...project.root }, undo: undoable( project ),
                understanding: project.understanding ?? null, understanding_marked: project.understanding_marked ?? null,
                suggested_instructions: project.suggested_instructions ?? null, plan: project.plan ?? null };
        } );

        items.sort( ( left, right ) => ( left.updated < right.updated ? 1 : -1 ) );
        emit( { type: 'projects.list', items } );
    }

    function emitActivity()
    {
        const items = events.map( ( event ) => ( { ...event } ) )
            .sort( ( left, right ) => ( left.time < right.time ? 1 : left.time > right.time ? -1 : 0 ) );

        emit( { type: 'activity.list', items, before: null } );
    }

    function recordEvent( event )
    {
        events.push( { time: new Date( options.now() ).toISOString(), who: 'you', ...event } );
    }

    /** As the session's: an event about something deleted keeps its kind and time, and loses the name. */
    function forgetEverywhere( identifier )
    {
        for ( const event of events )
        {
            if ( event.conversation === identifier )
            {
                delete event.conversation;
                delete event.name;
            }

            if ( event.project === identifier )
            {
                delete event.project;

                if ( event.conversation === undefined )
                {
                    delete event.name;
                    delete event.path;
                }
            }

            if ( event.from === identifier )
                delete event.from;

            // A project placed within the deleted one, or moved out of it, keeps neither its id nor its name.
            for ( const field of [ 'within', 'from_within' ] )
            {
                if ( event[ field ] === identifier )
                {
                    event[ field ] = null;
                    delete event[ field + '_name' ];
                }
            }
        }
    }

    function emitConversations()
    {
        const values = Array.from( conversations.values() );
        const items = values.map( conversationItem );
        const message = { type: 'conversations.list', items };

        emit( message );
    }

    function installedItem( model )
    {
        return { name: model.name, display_name: model.display_name ?? '', size_bytes: model.size_bytes,
            quantization: model.quantization, family: model.family };
    }

    /** A fixture as the publisher offers it, planned as the session plans it: on the whole card when one is resident. */
    function publishedItem( model )
    {
        const facts = model.published;
        const fits = facts.planned_context !== null;

        return {
            name: model.name,
            display_name: model.display_name ?? '',
            size_bytes: model.size_bytes,
            quantization: model.quantization,
            installed: installed.has( model.name ),
            license: facts.license,
            agentic: facts.agentic,
            thinking: model.thinking_capable,
            tools: facts.tools,
            modalities: model.modalities,
            fits,
            agentic_here: fits && facts.agentic && facts.planned_context >= 65536,
            context_length: fits ? facts.planned_context : null,
            why_not: fits ? null : facts.why_not
        };
    }

    /** The library's ranking: agentic here first, then what fits, the larger download first within each. */
    function rankPublished( items )
    {
        const tier = ( item ) => item.agentic_here ? 0 : item.fits ? 1 : 2;

        return [ ...items ].sort( ( left, right ) => tier( left ) - tier( right ) || right.size_bytes - left.size_bytes );
    }

    /** Every fixture is published; the list is sent once the page has asked for it online, as the session's is. */
    function emitModels()
    {
        const onComputer = models.filter( ( model ) => installed.has( model.name ) );
        const installedItems = onComputer.map( installedItem );
        const published = publishedListed ? rankPublished( models.map( publishedItem ) ) : null;
        const first = published === null ? undefined : published.find( ( item ) => item.fits );
        const suggested = first === undefined ? null : first.name;
        const message = { type: 'models.list', installed: installedItems, published, suggested };

        if ( scenario.onboarding !== undefined )
            message.onboarding = publishedListed ? scenario.onboarding : null;

        emit( message );
    }

    function emitError( text, during )
    {
        const message = { type: 'error', text, during };

        emit( message );
    }

    // ---- Turns -------------------------------------------------------------------------------

    /**
     * The interview (AssistantOnboarding.md 4.4): once the terms are accepted and the onboarding model is loaded, Mila opens the
     * first chat with its own message.
     */
    function beginInterview()
    {
        if ( scenario.createInterview === undefined || interviewBegun || !licenseAccepted || !panesDone || session.model === null || session.busy )
            return;

        interviewBegun = true;
        emit( { type: 'interview', conversation_id: 'conversation-' + session.nextConversationNumber } );
        session.conversationId = 'conversation-' + session.nextConversationNumber;
        setupConversation = session.conversationId;
        setupSteps = setupTitles.map( ( objective ) => ( { objective, status: 'pending', said: '' } ) );
        session.nextConversationNumber = session.nextConversationNumber + 1;
        const turnId = 'turn-' + session.nextTurnNumber;
        session.nextTurnNumber = session.nextTurnNumber + 1;
        session.busy = true;

        reply = { turnId, request: { text: '', attachment_ids: [], opener: true }, attachments: [], steps: scenario.createInterview(),
            next: 0, waiting: null, thought: '', answer: '', toolCalls: [], rounds: [] };

        emitState();
        scheduleNextStep();
    }

    /** An objective of the setup marked, as the session's interview tools mark it, and kept with the setup's chat. */
    function markSetupStep( index, status, said )
    {
        if ( setupSteps === null )
            return;

        setupSteps[ index ] = { objective: setupTitles[ index ], status, said: said ?? '' };

        const stored = conversations.get( setupConversation );

        if ( stored !== undefined )
            stored.setup = setupSteps.map( ( step ) => ( { ...step } ) );
    }

    /** remember_about_user in any chat, the interview's included, as the session's tool keeps it (AssistantPersonRecord.md 3). */
    function rememberCall( message )
    {
        if ( message.name !== 'remember_about_user' )
            return;

        let parsed = {};

        try
        {
            parsed = JSON.parse( message.arguments );
        }
        catch
        {
            parsed = {};
        }

        const title = conversations.get( session.conversationId )?.title ?? '';
        keepAboutPerson( parsed.text, parsed.kind, { conversation: session.conversationId, title }, session.model?.name ?? 'mock' );
    }

    /** The interview's own tool calls, as the session's tools handle them. */
    function setupCall( message )
    {
        if ( interviewFinished || session.conversationId !== setupConversation )
            return;

        let parsed = {};

        try
        {
            parsed = JSON.parse( message.arguments );
        }
        catch
        {
            parsed = {};
        }

        if ( message.name === 'remember_name' && typeof parsed.name === 'string' )
        {
            person.person_name = parsed.name;
            markSetupStep( 0, 'done', parsed.name );
        }

        if ( message.name === 'skip_question' && ( parsed.question === 'name' || parsed.question === 'setup' ) && setupSteps[ 0 ].status === 'pending' )
            markSetupStep( 0, 'skipped', null );

        // The name answered or skipped: the setup ends, and its chat ends after this reply (AssistantPersonRecord.md 6).
        if ( setupSteps.every( ( step ) => step.status !== 'pending' ) )
            interviewFinished = true;
    }

    /** At launch, before any pane is answered: the published list read, and the onboarding model's download begun (4.4). */
    /** The onboarding model onto the computer, once agreed, then loaded. */
    function getOnboardingModel()
    {
        if ( !installed.has( scenario.onboarding ) )
            installModel( { name: scenario.onboarding, onboarding: true } );
        else if ( session.model === null )
            loadModel( { name: scenario.onboarding, onboarding: true } );
    }

    /** `onboarding.download`: the person agreed on Getting Mila Ready. */
    function agreeToDownload()
    {
        if ( heldByLicense( 'install' ) )
            return;

        downloadAgreed = true;
        emitState();

        if ( publishedListed )
            getOnboardingModel();
    }

    /** `onboarding.panes_done`: the person reached the end of the panes; the interview may open. */
    function finishPanes()
    {
        panesDone = true;
        emitState();
        beginInterview();
    }

    function beginOnboarding()
    {
        const answer = () =>
        {
            if ( scenario.publisher === 'unreachable' )
            {
                emitError( 'Could not list the models that can be installed: the connection failed.', 'models' );
                emitModels();

                return;
            }

            publishedListed = true;
            emitModels();
            emitState();

            // As the session's: nothing downloads until the person has agreed (AssistantOnboarding.md 4.3, round 9).
            if ( downloadAgreed )
                getOnboardingModel();
        };

        options.schedule( answer, planningMilliseconds );
    }

    function startTurn( request )
    {
        if ( heldByLicense( 'turn' ) )
            return;

        if ( session.busy )
        {
            emitError( 'A reply is still being written. Stop it first, or wait for it to finish.', 'turn' );

            return;
        }

        if ( session.model === null )
        {
            emitError( 'No model is loaded. Choose one from the model menu.', 'turn' );

            return;
        }

        // As the session's: the setup's chat hands off, and what is written there starts a new one, in no project.
        if ( session.conversationId !== null && typeof conversations.get( session.conversationId )?.ended === 'string' )
            newConversation();

        // As the session's: a chat has one context, so a message written in another begins a new chat there, the
        // conversation going on.
        const chatContext = typeof request.focus === 'string' && projects.has( request.focus ) ? request.focus : null;
        const written = session.history.some( ( message ) => message.role === 'user' );

        if ( session.conversationId !== null && written && chatContext !== ( session.context ?? null ) )
        {
            const left = conversations.get( session.conversationId );

            if ( left !== undefined )
                left.ended = new Date( options.now() ).toISOString();

            session.conversationId = null;
            session.history = [];
        }

        // Where the person is when they write: the Workspace, or one project (AssistantMasterSession.md 4.2).
        useFocus( request.focus ?? null );

        if ( session.conversationId === null )
        {
            const identifier = 'conversation-' + session.nextConversationNumber;
            session.nextConversationNumber = session.nextConversationNumber + 1;
            session.conversationId = identifier;
            session.context = chatContext;
        }
        else if ( !written )
        {
            session.context = chatContext;
        }

        const turnId = 'turn-' + session.nextTurnNumber;
        const sent = takeAttachments( request.attachment_ids );
        const stored = conversations.get( session.conversationId );
        const context = { attachments: sent, model: session.model, conversationId: session.conversationId,
            title: stored === undefined ? unnamedTitle( session.project ) : stored.title, project: session.project, projects, conversations,
            turnNumber: session.nextTurnNumber };
        session.nextTurnNumber = session.nextTurnNumber + 1;
        session.busy = true;

        reply = {
            turnId,
            request,
            attachments: sent,
            steps: scenario.createReply( request, context ),
            next: 0,
            waiting: null,
            thought: '',
            answer: '',
            toolCalls: [],
            rounds: []
        };

        emitState();
        scheduleNextStep();
    }

    function scheduleNextStep()
    {
        if ( reply.next >= reply.steps.length )
            return;

        const step = reply.steps[ reply.next ];
        pending = options.schedule( playStep, step.delay );
    }

    function playStep()
    {
        pending = null;

        const step = reply.steps[ reply.next ];
        reply.next = reply.next + 1;

        if ( step.branches !== undefined )
        {
            askOrContinue( step );

            return;
        }

        const message = { ...step.message, stream_id: streamId, turn_id: reply.turnId };

        if ( message.type === 'turn.begin' )
            message.conversation_id = session.conversationId;

        // As the session's: the reply is stored after the person's message, as the next of the chat's messages.
        if ( message.type === 'turn.end' )
            message.message = session.history.length + 1;

        record( message );
        emit( message );

        // A note_understanding call the scenario scripts is kept on the chat's project, as the session keeps it.
        if ( step.note !== undefined )
            noteInProject( step.note );

        if ( message.type === 'turn.end' )
        {
            finishTurn( message );

            return;
        }

        scheduleNextStep();
    }

    /** As the session's: a note from a chat that read from outside is kept beside the clean one, which it never replaces. */
    function noteInProject( note )
    {
        const project = session.project === null ? undefined : projects.get( session.project );

        if ( project === undefined )
            return;

        const made = { ...note, made: new Date( options.now() ).toISOString() };

        if ( made.exposed === true )
            project.understanding_marked = made;
        else
            project.understanding = made;

        recordEvent( { kind: made.exposed === true ? 'understanding.marked' : 'understanding.noted', who: 'mila', project: project.id,
            conversation: session.conversationId, name: project.name } );
        emitProjects();
        emitActivity();
    }

    /** `instructions.decide`: the instructions Mila suggested for a project, used or declined. */
    function decideInstructions( request )
    {
        const project = projects.get( request.project );
        const suggested = project?.suggested_instructions ?? null;

        if ( suggested === null || suggested.id !== request.id )
        {
            emitError( 'Those instructions are no longer waiting.', null );
            emitProjects();

            return;
        }

        const use = request.decision === 'use';

        if ( use )
        {
            project.instructions = suggested.instructions;
            project.instructions_from = 'mila';
        }

        project.suggested_instructions = null;

        // What became of it is kept on the call that made it, where the chat draws it.
        for ( const conversation of conversations.values() )
        {
            for ( const call of ( conversation.messages ?? [] ).flatMap( ( message ) => message.tool_calls ?? [] ) )
            {
                if ( call.offer?.kind === 'instructions' && call.offer.id === suggested.id )
                    call.offer = { ...call.offer, state: use ? 'used' : 'declined' };
            }
        }

        recordEvent( { kind: use ? 'project.instructions' : 'instructions.declined', project: project.id, name: project.name, ...( use ? { suggested: true } : {} ) } );
        emitProjects();
        emitConversations();
        emitActivity();
    }

    /** `project.update` with `understanding`: the person's edit of the note named, keeping its mark and what it rests on, or null to clear it. */
    function changeUnderstanding( project, noteId, value )
    {
        const where = [ 'understanding', 'understanding_marked' ].find( ( kept ) => project[ kept ] && project[ kept ].id === noteId );

        if ( where === undefined )
        {
            emitError( 'Mila has written that note again since. Look at it as it is now.', null );

            return;
        }

        const current = project[ where ];

        if ( value === null )
        {
            project[ where ] = null;
            recordEvent( { kind: 'understanding.cleared', project: project.id, name: project.name } );
        }
        else
        {
            const summary = typeof value.summary === 'string' ? value.summary.trim() : current.summary;

            if ( summary.length === 0 )
            {
                emitError( 'The note was not changed: a note needs a summary.', null );

                return;
            }

            // As the session's: an edited note has an id of its own, so a chat that read it before must read it again.
            project[ where ] = {
                ...current,
                id: 'note-edited-' + options.now(),
                summary,
                questions: Array.isArray( value.questions ) ? value.questions.map( String ).filter( ( line ) => line.trim().length > 0 ) : current.questions,
                next: typeof value.next === 'string' ? value.next.trim() : current.next,
                edited: new Date( options.now() ).toISOString(),
                source: { ...current.source, author: 'person' }
            };
            recordEvent( { kind: 'understanding.edited', project: project.id, name: project.name } );
        }

        emitProjects();
        emitActivity();
    }

    /** As the session's: a deleted chat takes every note that rests on it (AssistantInterface.md 8). */
    function clearNotesFrom( conversationId )
    {
        for ( const project of projects.values() )
        {
            for ( const where of [ 'understanding', 'understanding_marked' ] )
            {
                const note = project[ where ] ?? null;

                if ( note !== null && Array.isArray( note.derived_from ) && note.derived_from.some( ( source ) => source.conversation === conversationId ) )
                {
                    project[ where ] = null;
                    recordEvent( { kind: 'understanding.cleared', project: project.id, name: project.name, because: 'chat.deleted' } );
                }
            }
        }
    }

    /**
     * A tool allowed in this conversation runs without asking (MilaAssistant.md section 4.5); any
     * other waits for turn.tool_decision, with nothing scheduled until it comes.
     */
    function askOrContinue( step )
    {
        if ( allowedTools.has( step.tool ) )
        {
            continueWith( step.branches.allow );

            return;
        }

        const approval = { ...step.message, stream_id: streamId, turn_id: reply.turnId };

        // As the session's: a chat in a project holds its root already, so no folder is offered to choose among.
        if ( step.tool === 'request_folder' )
            approval.folders = [];

        reply.waiting = step;
        emit( approval );
    }

    function continueWith( steps )
    {
        reply.steps = [ ...reply.steps.slice( 0, reply.next ), ...steps ];
        scheduleNextStep();
    }

    function decideTool( request )
    {
        const waiting = reply === null ? null : reply.waiting;
        const answers = waiting !== null && request.turn_id === reply.turnId && request.call_id === waiting.message.call_id;

        if ( !answers || !waiting.message.choices.includes( request.decision ) )
        {
            ignore( request );

            return;
        }

        // request_folder's allowing answer names the folder chosen, as the session's must (AssistantInterface.md 5.5).
        const folderAsked = waiting.tool === 'request_folder';
        const chosen = typeof request.folder === 'string' && request.folder.length > 0 ? request.folder : null;

        if ( folderAsked && request.decision !== 'deny' && chosen === null )
        {
            ignore( request );

            return;
        }

        reply.waiting = null;

        // The project's root is held at the project's access; any other folder is this chat's alone, read first.
        if ( folderAsked && chosen !== null )
        {
            const project = session.project === null ? null : projects.get( session.project ) ?? null;
            const held = project !== null && project.root !== null && project.root.path === chosen ? project.root : undefined;

            session.folder = chosen;
            session.folderAccess = held === undefined ? 'read' : held.access;
            session.folderFromProject = held !== undefined;
            emitState();
        }

        const call = reply.toolCalls.find( ( candidate ) => candidate.call_id === request.call_id );

        if ( call !== undefined )
            call.decision = request.decision;

        if ( request.decision === 'allow_conversation' )
            allowedTools.add( waiting.tool );

        const steps = request.decision === 'deny' ? waiting.branches.deny : waiting.branches.allow;
        continueWith( steps );
    }

    function record( message )
    {
        if ( message.type === 'turn.text' && message.channel === 'thought' )
            reply.thought = reply.thought + message.text;

        if ( message.type === 'turn.text' && message.channel === 'answer' )
            reply.answer = reply.answer + message.text;

        if ( message.type === 'turn.tool_call' )
        {
            const call = { call_id: message.call_id, name: message.name, summary: message.summary, arguments: message.arguments, decision: null, result: null, is_error: false };
            reply.toolCalls.push( call );
            setupCall( message );
            rememberCall( message );
        }

        if ( message.type === 'turn.tool_result' )
            recordToolResult( message );

        // Done as the call runs, on the person's yes in words, and kept with the call, as the session keeps it, so the chat
        // and the overview read it from there (5.4, 6).
        if ( message.type === 'turn.offer' )
        {
            const made = makeOffered( message.offer, session.conversationId, message.call_id );
            const { chats, ...offer } = message.offer;

            message.offer = { ...offer, project: made, root: projects.get( made ).root.path, moved: false };

            const call = reply.toolCalls.find( ( candidate ) => candidate.call_id === message.call_id );

            if ( call !== undefined )
                call.offer = { ...message.offer };
        }

        // Kept with the call, as the session keeps it, so a chat opened again says where Mila went (5.2).
        if ( message.type === 'turn.went' )
        {
            const call = reply.toolCalls.find( ( candidate ) => candidate.call_id === message.call_id );

            if ( call !== undefined )
                call.went = { place: message.place, text: message.text };
        }

        if ( message.type === 'turn.round_end' )
            reply.rounds.push( message );
    }

    function recordToolResult( message )
    {
        const call = reply.toolCalls.find( ( candidate ) => candidate.call_id === message.call_id );

        if ( call === undefined )
            return;

        call.result = message.result;
        call.is_error = message.is_error;

        // The project it worked in and when, as the session stores it, so a change there is that project's session.
        call.project = session.project;
        call.time = new Date( options.now() ).toISOString();
    }

    function stopTurn()
    {
        if ( reply === null )
            return;

        if ( pending !== null )
            options.cancel( pending );

        pending = null;

        const end = { type: 'turn.end', stream_id: streamId, turn_id: reply.turnId, finish: 'cancelled', answer: reply.answer,
            message: session.history.length + 1 };

        emit( end );
        finishTurn( end );
    }

    function storedStats( finish )
    {
        let prefillMs = 0;
        let tokens = 0;
        let decodeSeconds = 0;

        for ( const round of reply.rounds )
        {
            prefillMs = prefillMs + round.prefill_ms;
            tokens = tokens + round.tokens;
            decodeSeconds = decodeSeconds + round.tokens / round.tokens_per_second;
        }

        const rate = decodeSeconds > 0 ? Math.round( 10 * tokens / decodeSeconds ) / 10 : 0;

        return { prefill_ms: prefillMs, tokens_per_second: rate, tokens, rounds: reply.rounds.length, finish };
    }

    function finishTurn( end )
    {
        const stamp = new Date( options.now() );
        const updated = stamp.toISOString();
        const sentAttachments = reply.attachments.length > 0 ? reply.attachments : null;
        const userMessage = { role: 'user', content: storedContent( reply.request ), thought: null, tool_calls: null, attachments: sentAttachments, stats: null,
            focus: typeof reply.request.focus === 'string' && projects.has( reply.request.focus ) ? reply.request.focus : null };
        const toolCalls = reply.toolCalls.length > 0 ? reply.toolCalls : null;
        const thought = reply.thought.length > 0 ? reply.thought : null;
        const stats = storedStats( end.finish );
        const assistantMessage = { role: 'assistant', content: end.answer, thought, tool_calls: toolCalls, attachments: null, stats };
        // The interview's first message is Mila's, with none from the person before it.
        const opener = reply.request.opener === true;

        if ( !opener )
            session.history.push( userMessage );

        session.history.push( assistantMessage );

        const existing = conversations.get( session.conversationId );

        if ( existing === undefined )
        {
            const title = opener ? 'Greetings' : unnamedTitle( session.project );
            const created = {
                id: session.conversationId,
                title,
                named: opener,
                model: session.model.name,
                folder: session.folderFromProject ? null : session.folder,
                project: session.context ?? null,
                folderFromProject: false,
                created: updated,
                updated,
                messages: session.history.slice()
            };

            // The setup's chat carries what the setup has to accomplish from its first message, and no plan.
            if ( session.conversationId === setupConversation && setupSteps !== null )
                created.setup = setupSteps.map( ( step ) => ( { ...step } ) );

            conversations.set( session.conversationId, created );
        }
        else
        {
            existing.updated = updated;
            existing.messages = session.history.slice();
            existing.project = session.context ?? null;
        }

        // As the session's: the setup's chat ends after the reply that ended the setup, kept under its own name.
        const kept = conversations.get( session.conversationId );

        if ( session.conversationId === setupConversation && interviewFinished && kept !== undefined && kept.ended === undefined )
            kept.ended = updated;

        session.busy = false;
        reply = null;

        emitState();
        emitConversations();
        emitProjects();
        emitActivity();
    }

    // ---- Projects Mila makes (AssistantInterface.md 5.4 and 6) -------------------------------

    /**
     * As the session's make_project: the project made with the folder the conversation was given in the Workspace, else
     * one Mila makes named for it; no chat moves, and the conversation turns to it (AssistantMasterSession.md 4.1).
     * @return Its id.
     */
    function makeOffered( offer, conversationId, callId )
    {
        const stamp = new Date( options.now() ).toISOString();
        const identifier = 'project-mock-' + nextProjectNumber;
        nextProjectNumber = nextProjectNumber + 1;

        const asking = conversationId === session.conversationId && session.project === null && session.folder !== null;
        const root = asking ? { path: session.folder, access: session.folderAccess } : proposedRoot( offer.name );

        projects.set( identifier, { v: 1, id: identifier, name: nameWithRoot( offer.name, root ), purpose: offer.purpose ?? '', instructions: '', root,
            created: stamp, updated: stamp, suggested: { conversation_id: conversationId, call_id: callId } } );
        recordEvent( { kind: 'project.made', project: identifier, name: offer.name, suggested: true, conversation: conversationId,
            root: root.path } );

        if ( conversationId === session.conversationId )
        {
            session.folderFromProject = false;
            useFocus( identifier );

            // A Workspace chat the project was made from goes with it, whole.
            if ( ( session.context ?? null ) === null )
                session.context = identifier;

            // The window brings it into focus as well, as for a project the person makes.
            emitProjects();
            emit( { type: 'project.made', id: identifier } );
        }

        return identifier;
    }

    /** `project.undo`: a project made from a suggestion goes while nothing has changed it; its chats return to none. */
    function undoProject( request )
    {
        const project = projects.get( request.id );

        if ( project === undefined || !undoable( project ) )
        {
            emitError( 'That project can no longer be undone. It can be deleted from its page.', null );
            emitProjects();

            return;
        }

        for ( const conversation of conversations.values() )
        {
            if ( conversation.project === project.id )
            {
                conversation.project = null;
                conversation.folderFromProject = false;
            }
        }

        if ( session.project === project.id )
        {
            session.project = null;
            session.folderFromProject = false;
        }

        // The folder Mila made goes with it while empty, which the mock's always is; a chat holding it lets it go.
        if ( project.root?.made === true && session.folder === project.root.path )
        {
            session.folder = null;
            session.folderAccess = 'read';
        }

        const offered = conversations.get( project.suggested.conversation_id );
        const call = offered === undefined ? null : callWithOffer( offered.messages, project.suggested.call_id );

        if ( call !== null )
            call.offer.state = 'undone';

        releaseHeld( project );
        projects.delete( project.id );
        forgetEverywhere( project.id );
        recordEvent( { kind: 'project.undone', name: project.name } );
        emitWorkspace();
    }

    // ---- Attachments -------------------------------------------------------------------------

    const decodeMilliseconds = 140;

    /**
     * The accepted attachments a turn names, as a stored message keeps them; each is used once.
     */
    function takeAttachments( identifiers = [] )
    {
        const taken = [];

        for ( const identifier of identifiers )
        {
            const attachment = attachments.get( identifier );

            if ( attachment === undefined || attachment.status !== 'accepted' )
                continue;

            const stored = { kind: attachment.kind, name: attachment.name };
            taken.push( stored );
            attachments.delete( identifier );
        }

        return taken;
    }

    /** As the session stores a message: a string when all of it was typed, else its text with where each part came from. */
    function storedContent( request )
    {
        const texts = ( request.parts ?? [] ).filter( ( part ) => part.type === 'text' );

        return texts.every( ( part ) => part.source === 'typed' ) ? request.text : texts.map( ( part ) => ( { ...part } ) );
    }

    function refusalFor( request )
    {
        if ( session.model === null )
            return 'No model is loaded to read it.';

        if ( request.kind !== 'image' && request.kind !== 'audio' )
            return 'Only pictures can be attached: PNG, JPEG, WebP and HEIC.';

        if ( !session.model.modalities.includes( request.kind ) )
        {
            const what = request.kind === 'image' ? 'images' : 'audio';

            return session.model.name + ' cannot take ' + what + '.';
        }

        if ( request.path === null || request.path.length === 0 )
            return 'That file could not be found on this computer.';

        return null;
    }

    function addAttachment( request )
    {
        const attachment = { kind: request.kind, name: request.name, status: 'pending' };
        const decide = () => decideAttachment( request );

        if ( options.log !== undefined )
            options.log( 'attachment ' + request.attachment_id + ' at ' + request.path );

        attachments.set( request.attachment_id, attachment );
        options.schedule( decide, decodeMilliseconds );
    }

    function decideAttachment( request )
    {
        const attachment = attachments.get( request.attachment_id );

        if ( attachment === undefined )
            return;

        const reason = refusalFor( request );

        if ( reason !== null )
        {
            attachments.delete( request.attachment_id );

            const refused = { type: 'attachment.refused', attachment_id: request.attachment_id, reason };
            emit( refused );

            return;
        }

        attachment.status = 'accepted';

        const sizeBytes = scenario.sample === undefined ? 0 : scenario.sample.sizeBytes;
        const accepted = { type: 'attachment.accepted', attachment_id: request.attachment_id, kind: request.kind, name: request.name, size_bytes: sizeBytes };
        emit( accepted );
    }

    function removeAttachment( request )
    {
        attachments.delete( request.attachment_id );
    }

    // ---- Conversations -----------------------------------------------------------------------

    /**
     * A chat begins with no folder; it gains one when the person answers request_folder (AssistantInterface.md 5.5). One
     * begun in a project holds its root from the start, at the project's access (AssistantProjects.md 2.1).
     */
    /**
     * As the session's: *New chat* ends the one under way, kept as it stands; the new one begins with no folder and in no
     * project, its focus coming with its first message (AssistantMasterSession.md 4.2, 5).
     */
    function newConversation()
    {
        const ended = session.conversationId === null ? undefined : conversations.get( session.conversationId );

        if ( ended !== undefined )
            summarizeSessions( ended );

        session.conversationId = null;
        session.project = null;
        session.context = null;
        session.folder = null;
        session.folderAccess = 'read';
        session.folderFromProject = false;
        session.history = [];
        allowedTools.clear();

        emitState();
        emitConversations();
    }

    /** As the session's summarizeProjectSessions: Mila's words for each project session of the chat that ends. */
    function summarizeSessions( conversation )
    {
        const kept = { ...( conversation.project_sessions ?? {} ) };

        for ( const each of summarizeConversation( conversation ).sessions )
        {
            if ( typeof kept[ each.project ]?.summary === 'string' )
                continue;

            const name = projects.get( each.project )?.name ?? 'the project';
            const files = each.wrote.map( ( file ) => file.path ).join( ', ' );

            kept[ each.project ] = { summary: files.length > 0 ? 'Wrote ' + files + ' in ' + name + '.' : 'Worked in ' + name + '.',
                exposed: false };
        }

        conversation.project_sessions = kept;
    }

    /**
     * As the session's useFocus: the project the person is in as they write, whose root the reply works in at the
     * project's access; in the Workspace a project's folder goes, one the chat was given itself staying (4.2).
     */
    function useFocus( focus )
    {
        const project = typeof focus === 'string' ? projects.get( focus ) ?? null : null;

        if ( ( project === null ? null : project.id ) === session.project )
            return;

        session.project = project === null ? null : project.id;

        if ( project !== null && project.root !== null )
        {
            session.folder = project.root.path;
            session.folderAccess = project.root.access;
            session.folderFromProject = true;
        }
        else if ( session.folderFromProject )
        {
            session.folder = null;
            session.folderAccess = 'read';
            session.folderFromProject = false;
        }
    }

    // ---- Projects (AssistantInterface.md phase 4) -------------------------------------------

    /** After any change to projects or where chats are, as the session sends. */
    function emitWorkspace()
    {
        emitProjects();
        emitConversations();
        emitState();
        emitActivity();
    }

    function newProject( request )
    {
        const name = typeof request.name === 'string' ? request.name.trim() : '';

        if ( name.length === 0 )
        {
            emitError( 'A project needs a name.', null );

            return;
        }

        const stamp = new Date( options.now() ).toISOString();
        const identifier = 'project-mock-' + nextProjectNumber;
        nextProjectNumber = nextProjectNumber + 1;

        // The folder the person chose in the sheet, else one made for it (AssistantProjects.md 2.1).
        const root = typeof request.root === 'string' && request.root.length > 0
            ? { path: request.root, access: 'read_write' } : proposedRoot( name );

        projects.set( identifier, { v: 1, id: identifier, name: nameWithRoot( name, root ), purpose: typeof request.purpose === 'string' ? request.purpose.trim() : '',
            instructions: '', root, created: stamp, updated: stamp } );
        recordEvent( { kind: 'project.made', project: identifier, name } );

        emitWorkspace();
        emit( { type: 'project.made', id: identifier } );
    }

    /**
     * As the session's: `{access}` narrows or widens the project's root; `{path}` moves it, only while it is the folder
     * Mila made. @return Whether it changed; a refusal is said.
     */
    function changeRoot( project, requested )
    {
        const root = project.root;

        if ( root === null || requested === null || typeof requested !== 'object' )
        {
            emitError( 'That project has no folder to change.', null );

            return false;
        }

        if ( Object.hasOwn( requested, 'access' ) )
        {
            root.access = requested.access === 'read_write' ? 'read_write' : 'read';
            recordEvent( { kind: 'project.folder_access', project: project.id, path: root.path, access: root.access } );
        }
        else if ( root.made !== true )
        {
            emitError( 'Only the folder Mila made for a project, while it is still empty, can be changed. Move the project\'s folder on disk instead.', null );

            return false;
        }
        else
        {
            const from = root.path;

            project.root = { path: String( requested.path ), access: 'read_write' };
            recordEvent( { kind: 'project.folder_changed', project: project.id, path: project.root.path, from } );
        }

        if ( session.project === project.id )
            holdRoot( project );

        return true;
    }

    /** The id of the project that holds @p project, or null for the Workspace, as the session reads `within`. */
    function holderOf( project )
    {
        return typeof project.within === 'string' && projects.has( project.within ) ? project.within : null;
    }

    /** As the session's placementProblem: a project is never within itself or within a project it holds. */
    function placementProblem( project, within )
    {
        if ( within === null )
            return null;

        const holder = projects.get( within );

        if ( holder === undefined )
            return 'The project to place it in is no longer stored.';

        if ( within === project.id )
            return 'A project cannot be within itself.';

        const seen = new Set( [ within ] );

        for ( let at = holderOf( holder ); at !== null && !seen.has( at ); at = holderOf( projects.get( at ) ) )
        {
            if ( at === project.id )
                return 'The project ' + holder.name + ' is within this one, so this one cannot be within it.';

            seen.add( at );
        }

        return null;
    }

    /** As the session's placeProject: the change and a `project.placed` event with the holders' names as they were. */
    function placeProject( project, within, details = {} )
    {
        const was = holderOf( project );
        const event = { kind: 'project.placed', project: project.id, name: project.name, within, from_within: was, ...details };

        if ( within !== null )
            event.within_name = projects.get( within ).name;

        if ( was !== null )
            event.from_within_name = projects.get( was ).name;

        project.within = within;
        project.updated = new Date( options.now() ).toISOString();
        recordEvent( event );
    }

    /** Before a project goes, the projects it holds move to where it is. */
    function releaseHeld( project )
    {
        const to = holderOf( project );

        for ( const held of projects.values() )
        {
            if ( held.id !== project.id && holderOf( held ) === project.id )
                placeProject( held, to, { because: 'holder_removed' } );
        }
    }

    function updateProject( request )
    {
        const project = projects.get( request.id );

        if ( project === undefined )
        {
            emitError( 'That project is no longer stored.', null );

            return;
        }

        if ( Object.hasOwn( request, 'within' ) )
        {
            const within = typeof request.within === 'string' ? request.within : null;
            const problem = placementProblem( project, within );

            if ( problem !== null )
            {
                emitError( problem, null );
                emitProjects();

                return;
            }

            placeProject( project, within );
            project.changed = true;
            emitWorkspace();

            return;
        }

        if ( Object.hasOwn( request, 'name' ) )
        {
            const name = String( request.name ).trim();

            if ( name.length === 0 )
            {
                emitError( 'A project needs a name.', null );

                return;
            }

            project.name = name;
            recordEvent( { kind: 'project.renamed', project: project.id, name } );
        }
        else if ( Object.hasOwn( request, 'purpose' ) )
        {
            project.purpose = String( request.purpose ).trim();
            recordEvent( { kind: 'project.purpose', project: project.id, name: project.name } );
        }
        else if ( Object.hasOwn( request, 'instructions' ) )
        {
            project.instructions = typeof request.instructions === 'string' ? request.instructions : '';
            project.suggested_instructions = null;
            delete project.instructions_from;
            recordEvent( { kind: 'project.instructions', project: project.id, name: project.name } );
        }
        else if ( Object.hasOwn( request, 'understanding' ) )
        {
            // The note is its own file and its own events, as the session keeps it; the project's record is unchanged.
            changeUnderstanding( project, request.note, request.understanding );

            return;
        }
        else if ( Object.hasOwn( request, 'root' ) )
        {
            if ( !changeRoot( project, request.root ) )
            {
                emitProjects();

                return;
            }
        }
        else
        {
            return;
        }

        project.updated = new Date( options.now() ).toISOString();
        project.changed = true;
        emitWorkspace();
    }

    function deleteProject( request )
    {
        const project = projects.get( request.id );

        if ( project === undefined )
        {
            emitError( 'That project is no longer stored.', null );

            return;
        }

        const deleting = request.conversations === 'delete';

        for ( const conversation of Array.from( conversations.values() ) )
        {
            if ( conversation.project !== project.id )
                continue;

            if ( deleting )
            {
                conversations.delete( conversation.id );
                forgetEverywhere( conversation.id );
            }
            else
            {
                conversation.project = null;
                conversation.folderFromProject = false;
            }
        }

        if ( session.project === project.id )
        {
            if ( deleting )
                newConversation();

            session.project = null;
            session.folderFromProject = false;
        }

        releaseHeld( project );
        projects.delete( project.id );
        forgetEverywhere( project.id );
        recordEvent( { kind: 'project.deleted' } );
        emitWorkspace();
    }

    function openConversation( request )
    {
        const conversation = conversations.get( request.id );

        if ( conversation === undefined )
        {
            emitError( 'That conversation is no longer stored.', null );

            return;
        }

        // As the session's: an earlier chat opens to be read, at once, even while a reply is under way; the person has one
        // conversation, and an earlier stretch of it is never written in again (AssistantMasterSession.md 7).
        emit( { type: 'conversation.loaded', id: conversation.id, title: conversation.title, model: conversation.model,
            folder: conversation.folder ?? null, project: conversation.project ?? null, messages: conversation.messages, plan: conversation.plan ?? null,
            ended: typeof conversation.ended === 'string', view: true } );
    }

    function renameConversation( request )
    {
        const conversation = conversations.get( request.id );
        const title = request.title.trim();

        if ( conversation === undefined || title.length === 0 )
            return;

        conversation.title = title;
        conversation.named = true;
        emitConversations();
    }

    function deleteConversation( request )
    {
        if ( !conversations.delete( request.id ) )
            return;

        for ( const id of request.forget ?? [] )
        {
            const at = personRecord.findIndex( ( entry ) => entry.id === id );

            if ( at >= 0 )
                personRecord.splice( at, 1 );
        }

        forgetEverywhere( request.id );
        clearNotesFrom( request.id );

        if ( session.conversationId === request.id )
            newConversation();

        emitProjects();
        emitConversations();
        emitActivity();
    }

    // ---- Settings ----------------------------------------------------------------------------

    function changeSetting( request )
    {
        if ( Object.hasOwn( request, 'context' ) )
            return changeContext( request.context );

        if ( Object.hasOwn( request, 'thinking' ) )
            return changeThinking( request.thinking );

        if ( Object.hasOwn( request, 'effort' ) )
            return changeEffort( request.effort );

        if ( Object.hasOwn( request, 'detail' ) )
            return changeDetail( request.detail );

        if ( Object.hasOwn( request, 'sampling' ) )
            return changeSampling( request.sampling );

        if ( Object.hasOwn( request, 'seed' ) )
            return changeSeed( request.seed );

        // What Mila calls the person, from Settings; empty or null forgets it.
        if ( Object.hasOwn( request, 'person_name' ) )
        {
            const value = request.person_name;

            if ( value !== null && typeof value !== 'string' )
            {
                emitError( 'What Mila calls you is text, or nothing.', 'settings' );

                return;
            }

            person.person_name = value === null ? '' : value.trim();

            return emitState();
        }

        // The mock keeps no key: it says only whether one is set, as the session does.
        if ( Object.hasOwn( request, 'search_key' ) )
        {
            session.webSearch = typeof request.search_key === 'string' && request.search_key.trim().length > 0;

            return emitState();
        }

        emitError( 'That is not a setting this session has.', 'settings' );
    }

    function changeContext( value )
    {
        if ( session.model === null )
        {
            emitError( 'Load a model before choosing its context window.', 'settings' );

            return;
        }

        if ( value === 'auto' )
        {
            session.contextLength = session.model.context_length;
            session.contextAutomatic = true;
        }
        else if ( Number.isInteger( value ) && value > 0 && value <= session.model.context_length )
        {
            session.contextLength = value;
            session.contextAutomatic = false;
        }
        else
        {
            const largest = session.model.context_length.toLocaleString( 'en-US' );
            const text = 'A context window of ' + value + ' does not fit this card. The largest that fits is ' + largest + '.';
            emitError( text, 'settings' );

            return;
        }

        emitState();
    }

    function changeThinking( value )
    {
        if ( session.model === null || !session.model.thinking_capable )
        {
            emitError( 'This model has no reasoning channel.', 'settings' );

            return;
        }

        session.thinking = value === true;
        emitState();
    }

    function changeEffort( value )
    {
        if ( session.model === null || session.model.effort_levels === null )
        {
            emitError( 'This model\'s thinking is on or off; it has no effort levels.', 'settings' );

            return;
        }

        if ( !session.model.effort_levels.includes( value ) )
        {
            emitError( 'Effort is one of ' + session.model.effort_levels.join( ', ' ) + '.', 'settings' );

            return;
        }

        session.effort = value;
        emitState();
    }

    function changeDetail( value )
    {
        if ( value !== 'off' && value !== 'thoughts' && value !== 'all' )
        {
            emitError( 'Detail is off, thoughts or all.', 'settings' );

            return;
        }

        session.detail = value;
        emitState();
    }

    function changeSampling( change )
    {
        if ( session.model === null || !Object.hasOwn( session.model.sampling, change.key ) )
        {
            emitError( 'That is not a sampling setting.', 'settings' );

            return;
        }

        if ( change.value === 'model' )
            delete session.sampling[ change.key ];
        else
            session.sampling[ change.key ] = change.value;

        emitState();
    }

    function changeSeed( value )
    {
        if ( !Number.isInteger( value ) || value < 0 )
        {
            emitError( 'A seed is a whole number, 0 or more.', 'settings' );

            return;
        }

        const message = { type: 'info', text: 'Sampler reseeded (' + value + ').' };

        emit( message );
        emitState();
    }

    // ---- Models ------------------------------------------------------------------------------

    const loadSteps = 8;
    const loadStepMilliseconds = 180;

    function loadModel( request )
    {
        // The onboarding model loads while the terms are read; only a turn waits on them (4.4).
        if ( request.onboarding !== true && heldByLicense( 'load' ) )
            return;

        const model = findModel( request.name );

        if ( model === null || !installed.has( model.name ) )
        {
            const text = 'No installed model is called ' + request.name + '.';
            emitError( text, 'load' );

            return;
        }

        if ( session.busy )
        {
            emitError( 'Wait for the reply to finish before loading another model.', 'load' );

            return;
        }

        session.busy = true;
        session.loading = model.name;
        emitState();
        scheduleLoadStep( model, 0 );
    }

    function scheduleLoadStep( model, done )
    {
        const step = () => playLoadStep( model, done );

        pending = options.schedule( step, loadStepMilliseconds );
    }

    function playLoadStep( model, done )
    {
        pending = null;

        const progress = { type: 'progress', task: 'load', label: 'Loading ' + model.name, done, total: loadSteps };
        emit( progress );

        if ( done < loadSteps )
        {
            const next = done + 1;
            scheduleLoadStep( model, next );

            return;
        }

        // A refused load leaves nothing resident, as the session's does: the model that was loaded is gone too.
        const refusals = scenario.refusals === undefined ? {} : scenario.refusals;
        const refusal = refusals[ model.name ];

        if ( refusal !== undefined )
        {
            session.model = null;
            session.loading = null;
            session.busy = false;
            emitError( 'Could not load ' + model.name + ': ' + refusal, 'load' );
            emitState();

            return;
        }

        // As the session's: a person returned to the interview's chat keeps it across the load.
        const onSetup = setupConversation !== null && session.conversationId === setupConversation && !interviewFinished;

        session.model = model;
        session.loading = null;
        session.contextLength = model.context_length;
        session.contextAutomatic = true;
        session.sampling = {};
        session.busy = false;
        session.conversationId = null;
        session.history = [];
        attachments.clear();
        allowedTools.clear();
        emitState();

        if ( onSetup )
            openConversation( { id: setupConversation } );

        beginInterview();
    }

    // Slow enough to see the card's bar move and to press Cancel.
    const installSteps = 40;
    const installStepMilliseconds = 150;

    // The install under way, its next step, and the steps an interrupted install had reached, by model. Nothing here
    // interrupts one but a Cancel, which deletes them; the map is the session's resume, kept for parity with it.
    let installing = null;
    let pendingInstall = null;
    const partialSteps = new Map();

    // Planning every published model takes a moment the page shows; the session's time is not measured yet.
    const planningMilliseconds = 900;

    function refreshModels( request )
    {
        if ( !request.online )
        {
            emitModels();

            return;
        }

        // Asked again for the onboarding model, as its Try again does: the list, then its download.
        if ( scenario.onboarding !== undefined )
        {
            beginOnboarding();

            return;
        }

        if ( scenario.publisher === 'unreachable' )
        {
            const answer = () =>
            {
                emitError( 'Could not list the models that can be installed: the connection failed.', 'models' );
                emitModels();
            };

            options.schedule( answer, planningMilliseconds );

            return;
        }

        const answer = () =>
        {
            publishedListed = true;
            emitModels();
        };

        options.schedule( answer, planningMilliseconds );
    }

    function installModel( request )
    {
        // The onboarding model downloads from launch: nothing in its terms restricts downloading (4.4).
        if ( request.onboarding !== true && heldByLicense( 'install' ) )
            return;

        const model = findModel( request.name );

        if ( model === null )
        {
            const text = 'Install failed: nothing published is called ' + request.name + '.';
            emitError( text, 'install' );

            return;
        }

        if ( installed.has( model.name ) )
        {
            const text = 'Install failed: ' + model.name + ' is already installed.';
            emitError( text, 'install' );

            return;
        }

        // As the session's: busy while it installs, and continuing from what a stopped install left.
        session.busy = true;
        installing = model;
        emitState();
        scheduleInstallStep( model, partialSteps.get( model.name ) ?? 0 );
    }

    function scheduleInstallStep( model, step )
    {
        const next = () => playInstallStep( model, step );

        pendingInstall = options.schedule( next, scenario.installStepMilliseconds ?? installStepMilliseconds );
    }

    /** As the session's Cancel: what arrived is deleted, and nothing is said, since the card shows it uninstalled. */
    function stopInstall()
    {
        if ( installing === null )
            return;

        options.cancel( pendingInstall );
        pendingInstall = null;

        partialSteps.delete( installing.name );
        installing = null;
        session.busy = false;
        emitModels();
        emitState();
    }

    /** The install's bytes as they arrive, across every file, then the model is on the computer. */
    function playInstallStep( model, step )
    {
        pendingInstall = null;

        const done = Math.round( model.size_bytes * step / installSteps );
        const progress = { type: 'progress', task: 'install', name: model.name, label: 'Installing ' + model.name, done,
            total: model.size_bytes };
        partialSteps.set( model.name, step );
        emit( progress );

        if ( step < installSteps )
        {
            scheduleInstallStep( model, step + 1 );

            return;
        }

        installed.add( model.name );
        partialSteps.delete( model.name );
        installing = null;
        session.busy = false;

        const said = { type: 'info', text: 'Installed ' + model.name + '.', during: 'install' };
        emit( said );
        emitModels();

        // As the session's: a model installed with nothing resident is loaded.
        if ( session.model === null && !session.busy )
        {
            const load = { name: model.name, onboarding: model.name === scenario.onboarding };
            loadModel( load );

            return;
        }

        emitState();
    }

    /** As the session's: the files go, a loaded model stays loaded, and a failure names no task. */
    function removeModel( request )
    {
        const model = findModel( request.name );

        if ( model === null || !installed.has( model.name ) )
        {
            const text = 'Remove failed: no installed model is called ' + request.name + '.';
            emitError( text, null );

            return;
        }

        installed.delete( model.name );
        emitModels();
    }

    // ---- Requests ----------------------------------------------------------------------------

    function handle( request )
    {
        switch ( request.type )
        {
            case 'ready':
                emitLicense();
                emitState();
                emitProjects();
                emitConversations();
                emitActivity();
                emitModels();

                if ( scenario.onboarding !== undefined && !onboardingAsked )
                {
                    onboardingAsked = true;
                    beginOnboarding();
                }

                return;

            case 'license.accept':
                return acceptLicense( request );

            case 'turn.send':
                return startTurn( request );

            case 'turn.stop':
                return stopTurn();

            case 'turn.tool_decision':
                return decideTool( request );

            case 'conversation.new':
                return newConversation();

            case 'project.new':
                return newProject( request );

            case 'project.update':
                return updateProject( request );

            case 'project.undo':
                return undoProject( request );

            case 'instructions.decide':
                return decideInstructions( request );

            // What Mila knows of the person, from Settings (AssistantPersonRecord.md 5).
            case 'person.add':
                if ( !keepAboutPerson( request.text, 'said', { source: 'settings' }, 'person' ) )
                    return emitError( 'Write one statement about yourself, of at most 300 characters.', 'settings' );

                return emitState();

            case 'person.keep':
            {
                const waiting = personRecord.find( ( entry ) => entry.id === request.id && entry.state === 'waiting' );

                if ( waiting === undefined )
                    return emitError( 'That entry is no longer waiting.', 'settings' );

                waiting.state = 'kept';
                delete waiting.had_read;

                return emitState();
            }

            case 'person.forget':
            {
                const at = personRecord.findIndex( ( entry ) => entry.id === request.id );

                if ( at < 0 )
                    return emitError( 'Mila keeps nothing about you under that entry.', 'settings' );

                personRecord.splice( at, 1 );

                return emitState();
            }

            case 'project.delete':
                return deleteProject( request );

            case 'activity.open':
                return emitActivity();

            // The window answers this; with no window, as in a browser, the mock does.
            case 'folder.choose':
                return emit( { type: 'folder.chosen', path: mockFolder } );

            case 'conversation.open':
            case 'conversation.view':
                return openConversation( request );

            case 'conversation.rename':
                return renameConversation( request );

            case 'reach.remove':
                return removeReach( request );

            case 'conversation.link_opened':
                return undefined;

            case 'creation.open':
                return openCreation( request );

            case 'project.tree':
                return listTree( request );

            // A project's app, or that it has none (AssistantProjectApps.md 4.1).
            case 'app.open':
                return emit( { type: 'app.loaded', project: request.project, app: apps.get( request.project ) ?? null } );

            // The page's kit and its checks of a new version (step 4): the mock's model writes no app, so nothing waits.
            case 'app.kit':
            case 'app.checked':
                return undefined;

            // An app's call on its project's data tools (step 3b), answered as the session's DataTools answers it.
            case 'app.call':
            {
                const data = appData.get( request.project );
                const outcome = data === undefined ? { problem: 'No such project.' }
                    : answerDataTool( data, request.tool, request.arguments ?? {}, data.tools );

                return emit( { type: 'app.result', id: request.id, ...outcome } );
            }

            // The mock's projects have no files to read into records (AssistantProjectApps.md 5): nothing to answer.
            case 'data.readers':
            case 'data.scan':
                return undefined;

            case 'project.file_action':
                return changeTree( request );

            case 'project.file_open':
                return openTreeFile( request );

            case 'project.programs':
                return listPrograms( request );

            case 'project.git_status':
                return listGitStatus( request );

            // Nothing changes on a mock's disk but what the explorer changes, which says so; the window shows a file.
            case 'project.watch':
            case 'project.reveal':
                return undefined;

            // A mock's program is never granted before, and runs nowhere once it is. The mock's programs are
            // calculators with a window, so each runs beside Mila until it is ended.
            case 'project.run_program':
                return emit( { type: 'program.grant_asked', project: request.project, path: request.path,
                    name: String( request.path ).split( '/' ).pop(), identity: 'mock-build-1', built: '2026-12-07T20:00:00Z',
                    libraries: [], writes_project: false, window: true } );

            case 'project.grant_program':
                return openWindowRun( request );

            case 'program.end':
                return endWindowRun( request.run );

            case 'conversation.delete':
                return deleteConversation( request );

            case 'onboarding.download':
                return agreeToDownload();

            case 'onboarding.panes_done':
                return finishPanes();

            case 'models.refresh':
                return refreshModels( request );

            case 'model.install':
                return installModel( request );

            case 'model.install_stop':
                return stopInstall();

            case 'model.remove':
                return removeModel( request );

            case 'settings.set':
                return changeSetting( request );

            case 'model.load':
                return loadModel( request );

            case 'attachment.add':
                return addAttachment( request );

            case 'attachment.remove':
                return removeAttachment( request );

            default:
                return ignore( request );
        }
    }

    /** A file a chat wrote, or a reply kept, as the session's `creation.loaded` describes it (AssistantInterface.md 4.9). */
    function openCreation( request )
    {
        const conversation = conversations.get( request.conversation_id );
        const loaded = conversation === undefined ? null : describeCreation( conversation, request, files );

        if ( loaded === null )
        {
            emitError( 'That file is no longer among what Mila created.', null );

            return;
        }

        emit( { type: 'creation.loaded', ...loaded } );
    }

    /** What the person took back of what Mila could reach (AssistantInterface.md 4.12). */
    function removeReach( request )
    {
        if ( request.kind === 'allowed' )
            allowedTools.delete( request.name );

        if ( request.kind === 'folder' )
            session.folder = null;

        emitState();
    }

    // ---- The Project Explorer (AssistantProjects.md 4), as the session's Assistant.ProjectExplorer answers it --------

    // Each root's files as the mock holds them: a folder is an object, a file its text.
    const trees = new Map();

    // Each root's git status, as the person's own Git would read it: the sample's root is their repository with one file
    // changed and one new since the last commit, and a file the explorer renames is new under its name (4.1).
    const gitChanges = new Map();
    const treeIgnored = new Set( [ 'node_modules', 'out', 'build', '.vs', '__pycache__', '.venv', 'target', '.DS_Store', 'Thumbs.db' ] );

    /** A small project's folder, with the files Mila wrote in the fixtures where its chats wrote them. */
    function sampleTree()
    {
        const tree = {
            '.gitignore': '__pycache__/\n',
            'README.md': '# Calculator\n\nA calculator for the command line.\n',
            'calc.py': 'def parse( text ):\n    return eval( text )\n',
            '__pycache__': { 'calc.cpython-313.pyc': '' },
            tests: { 'test_calc.py': 'def test_add(): ...\n' },
            docs: {},
            // A build's program, and one a build system made for itself, which is not listed (AssistantProjects.md 4.6).
            build: { 'calc.exe': '', CMakeFiles: { 'CompilerIdCXX.exe': '' } }
        };

        for ( const [ path, text ] of Object.entries( files ) )
        {
            const parts = path.split( '/' );
            let folder = tree;

            for ( const part of parts.slice( 0, -1 ) )
                folder = folder[ part ] ??= {};

            folder[ parts[ parts.length - 1 ] ] = text;
        }

        return tree;
    }

    /** The root a request names, a project's, or null for one the session does not hold. */
    function treeRoot( request )
    {
        const project = typeof request.project === 'string' ? projects.get( request.project ) : undefined;

        if ( project === undefined || project.root === null )
            return null;

        return { names: { project: project.id }, path: project.root.path, writable: project.root.access === 'read_write' };
    }

    function treeOf( root )
    {
        if ( !trees.has( root.path ) )
            trees.set( root.path, sampleTree() );

        return trees.get( root.path );
    }

    /** The folder or file at a relative path, or undefined; `.git`, `.mila` and `..` are never reached. */
    function entryAt( tree, path )
    {
        if ( path === '' )
            return tree;

        let at = tree;

        for ( const part of path.split( '/' ) )
        {
            if ( part === '' || part === '.' || part === '..' || part === '.git' || part === '.mila' || typeof at !== 'object' || !Object.hasOwn( at, part ) )
                return undefined;

            at = at[ part ];
        }

        return at;
    }

    function changesOf( root )
    {
        if ( !gitChanges.has( root.path ) )
            gitChanges.set( root.path, { 'calc.py': 'modified', 'tests/test_calc.py': 'new' } );

        return gitChanges.get( root.path );
    }

    /** As the session's Assistant.GitStatus: the root's changed files, read with nothing of the session's own waiting. */
    function listGitStatus( request )
    {
        const root = treeRoot( request );

        if ( root === null )
            return;

        emit( { type: 'project.git_status_listed', ...root.names, repository: true, files: { ...changesOf( root ) }, problem: null } );
    }

    /** As the session's Assistant.ProjectPrograms: each .exe in the root, a build system's own folders not searched. */
    function listPrograms( request )
    {
        const root = treeRoot( request );

        if ( root === null )
            return;

        const programs = [];
        const walk = ( folder, path ) =>
        {
            for ( const [ name, value ] of Object.entries( folder ) )
            {
                const at = path === '' ? name : path + '/' + name;

                if ( typeof value === 'object' && name !== 'CMakeFiles' && name !== '.git' )
                    walk( value, at );
                else if ( typeof value === 'string' && name.toLowerCase().endsWith( '.exe' ) )
                    programs.push( { path: at, name, built: new Date( options.now() ).toISOString(), window: true } );
            }
        };

        walk( treeOf( root ), '' );
        emit( { type: 'project.programs_listed', ...root.names, programs } );
    }

    function openWindowRun( request )
    {
        const run = nextWindowRun++;
        const named = { project: request.project, path: request.path, name: String( request.path ).split( '/' ).pop() };

        windowRuns.set( run, named );
        emit( { type: 'program.window_opened', run, ...named } );
    }

    function endWindowRun( run )
    {
        const named = windowRuns.get( run );

        if ( named === undefined )
            return;

        windowRuns.delete( run );
        emit( { type: 'program.window_closed', run, ...named, exit_code: null, ended: true, problem: null } );
    }

    function listTree( request )
    {
        const root = treeRoot( request );

        if ( root === null )
            return;

        const path = typeof request.path === 'string' ? request.path : '';
        const folder = entryAt( treeOf( root ), path );
        const start = Number.isInteger( request.start ) ? request.start : 0;
        const withIgnored = request.ignored === true;
        const listed = { type: 'project.tree_listed', ...root.names, path, entries: [], start, total: 0, ignored: withIgnored, problem: null };

        if ( folder === undefined || typeof folder !== 'object' )
        {
            emit( { ...listed, problem: 'This folder is no longer there.' } );

            return;
        }

        const insideIgnored = path.split( '/' ).some( ( part ) => treeIgnored.has( part ) );
        const entries = Object.entries( folder )
            .map( ( [ name, value ] ) => ( { name, kind: typeof value === 'object' ? 'folder' : 'file', ignored: insideIgnored || treeIgnored.has( name ), exact: true } ) )
            .filter( ( entry ) => withIgnored || !entry.ignored )
            .sort( ( left, right ) => left.kind !== right.kind ? ( left.kind === 'folder' ? -1 : 1 )
                : left.name.toLowerCase() < right.name.toLowerCase() ? -1 : left.name.toLowerCase() > right.name.toLowerCase() ? 1 : 0 );

        emit( { ...listed, entries: entries.slice( start, start + 500 ), total: entries.length } );
    }

    function changeTree( request )
    {
        const root = treeRoot( request );

        if ( root === null )
            return;

        const done = { type: 'project.file_done', ...root.names, action: request.action, path: request.path ?? '', name: request.name ?? '', problem: null };
        const refuse = ( problem ) => emit( { ...done, problem } );
        const name = typeof request.name === 'string' ? request.name : '';

        if ( !root.writable )
            return refuse( 'Mila holds this folder to read only. Change that on the project\'s page to make changes here.' );

        if ( name === '' || /[\\/]/.test( name ) || name === '.' || name === '..' || name === '.git' || name === '.mila' )
            return refuse( 'That name cannot be used.' );

        const tree = treeOf( root );
        const path = request.path ?? '';
        const parentPath = request.action === 'new_folder' ? path : path.split( '/' ).slice( 0, -1 ).join( '/' );
        const parent = entryAt( tree, parentPath );
        const own = path.split( '/' ).pop();

        if ( parent === undefined || typeof parent !== 'object' || ( request.action === 'rename' && ( path === '' || !Object.hasOwn( parent, own ) ) ) )
            return refuse( 'That is not in this folder.' );

        if ( Object.hasOwn( parent, name ) && !( request.action === 'rename' && own.toLowerCase() === name.toLowerCase() ) )
            return refuse( 'There is already something called ' + name + ' there.' );

        if ( request.action === 'new_folder' )
        {
            parent[ name ] = {};
        }
        else if ( request.action === 'rename' )
        {
            const moved = parent[ own ];
            const changes = changesOf( root );

            delete parent[ own ];
            parent[ name ] = moved;

            if ( typeof moved === 'string' )
            {
                delete changes[ path ];
                changes[ parentPath === '' ? name : parentPath + '/' + name ] = 'new';
            }
        }
        else
        {
            return refuse( 'That change is not one the explorer makes.' );
        }

        emit( done );
        emit( { type: 'project.tree_changed', ...root.names, paths: [ parentPath ] } );
    }

    function openTreeFile( request )
    {
        const root = treeRoot( request );
        const path = typeof request.path === 'string' ? request.path : '';
        const text = root === null || path === '' ? undefined : entryAt( treeOf( root ), path );

        if ( typeof text !== 'string' )
        {
            emitError( 'That file is no longer there.', null );

            return;
        }

        const separator = root.path.includes( '\\' ) ? '\\' : '/';
        const markdown = /\.(md|markdown)$/i.test( path );

        emit( { type: 'creation.loaded', creation: { ...root.names, kind: 'root_file', path, location: root.path + separator + path.split( '/' ).join( separator ) },
            content: text, content_kind: markdown ? 'markdown' : 'text', disk: null } );
    }

    function ignore( request )
    {
        if ( options.log !== undefined )
            options.log( 'ignored a request of type ' + request.type );
    }

    return { handle, scenario };
}
