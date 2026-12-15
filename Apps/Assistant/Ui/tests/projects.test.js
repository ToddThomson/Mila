// Projects (AssistantInterface.md phase 4): the page's selectors over projects, chats and events, and the mock's
// answers to the project messages, which stand in for the session's.

import { test } from 'node:test';
import assert from 'node:assert/strict';

import { createInitialState, reduce, projectState, workspaceOverview, barMode, barProject, activityDays, searchResults,
    reachOverview, projectSummaries, matchingProjects, listedChats, projectHere, projectFiles, projectHolder, projectsWithin,
    placesForProject, projectChats } from '../state.js';
import { projectEventText, unnamedTitle, titleHint } from '../format.js';
import { createMockSession } from '../mock/session.js';
import { summarizeConversation } from '../mock/fixtures.js';
import { createClock } from './clock.js';

const now = Date.UTC( 2026, 10, 19, 15, 0, 0 );
const hour = 60 * 60 * 1000;

function at( age )
{
    return new Date( now - age ).toISOString();
}

function apply( messages )
{
    let state = createInitialState();

    for ( const message of messages )
        state = reduce( state, message );

    return state;
}

function sessionState( fields )
{
    const stream = { stream_id: 's', parent_stream_id: null, conversation_id: fields.conversation ?? null, busy: fields.busy ?? false };

    return { type: 'session.state', model: 'm', busy: fields.busy ?? false, project: fields.project ?? null, folder: fields.folder ?? null,
        folder_access: fields.folder ? 'read' : null, folder_from_project: fields.fromProject ?? false, streams: [ stream ] };
}

function chat( id, project, fields )
{
    return { id, title: 'Chat ' + id, created: at( 5 * hour ), updated: fields?.updated ?? at( 2 * hour ), model: 'm', folder: fields?.folder ?? null,
        project, folder_from_project: fields?.fromProject ?? false, progress: fields?.progress ?? null, finish: fields?.finish ?? 'stop',
        reply_start: 'Hello', wrote: fields?.wrote ?? [], sent: [] };
}

function project( id, name, fields )
{
    return { v: 1, id, name, purpose: fields?.purpose ?? '', instructions: '', root: fields?.root ?? null, created: at( 10 * hour ),
        updated: fields?.updated ?? at( 10 * hour ) };
}

const stopped = { steps: 3, finished: 1, current: 'Add cases' };

function workspace( session )
{
    return apply( [
        sessionState( session ?? {} ),
        { type: 'projects.list', items: [ project( 'p-calc', 'Calculator app', { root: { path: 'C:\\calc', access: 'read_write' } } ),
            project( 'p-kyoto', 'Kyoto in November' ) ] },
        { type: 'conversations.list', items: [ chat( 'c-plan', 'p-calc', { progress: stopped } ), chat( 'c-trip', 'p-kyoto' ),
            chat( 'c-loose', null ), chat( 'c-cut', null, { finish: 'length' } ) ] } ] );
}

function aProjectWaitsOnThePersonWhenOneOfItsChatsNeedsThem()
{
    const state = workspace();

    assert.equal( projectState( state, 'p-calc' ), 'waiting' );
    assert.equal( projectState( state, 'p-kyoto' ), 'quiet' );
}

test( 'a project waits on the person when one of its chats needs them, and is quiet otherwise', aProjectWaitsOnThePersonWhenOneOfItsChatsNeedsThem );

function aProjectIsActiveWhileAReplyIsWrittenInOneOfItsChats()
{
    const replying = workspace( { busy: true, conversation: 'c-trip', project: 'p-kyoto' } );
    const newChat = workspace( { busy: true, conversation: null, project: 'p-kyoto' } );

    assert.equal( projectState( replying, 'p-kyoto' ), 'active' );
    assert.equal( projectState( newChat, 'p-kyoto' ), 'active' );
    assert.equal( workspaceOverview( replying ).activeCount, 1 );
}

test( 'a project is active while a reply is written in one of its chats, a new one included', aProjectIsActiveWhileAReplyIsWrittenInOneOfItsChats );

function theOverviewWithProjectsListsTheChatsInNone()
{
    const overview = workspaceOverview( workspace() );

    assert.equal( overview.projects.length, 2 );
    assert.deepEqual( overview.chats.map( ( item ) => item.id ).sort(), [ 'c-cut', 'c-loose' ] );

    // Todd, 2026-12-01: "There isn't 2. There is a chat and a session in a project."
    assert.equal( overview.chatCount, 2, 'a project\'s sessions are not chats' );
    assert.equal( overview.newest.project ?? null, null, 'the newest chat, not the newest session' );
    assert.deepEqual( overview.waitingProjects.map( ( summary ) => summary.project.id ), [ 'p-calc' ] );
}

test( 'the overview with projects lists the chats in none, and names the projects waiting', theOverviewWithProjectsListsTheChatsInNone );

function aProjectIsAsRecentAsItsLatestChat()
{
    const state = apply( [
        { type: 'projects.list', items: [ project( 'p-old', 'Old', { updated: at( 50 * hour ) } ), project( 'p-new', 'New', { updated: at( 40 * hour ) } ) ] },
        { type: 'conversations.list', items: [ chat( 'c1', 'p-old', { updated: at( hour ), wrote: [ { path: 'a.txt', tool: 'write_file' } ] } ) ] } ] );
    const summaries = projectSummaries( state, new Date( now ) );

    assert.equal( summaries[ 0 ].project.id, 'p-old' );
    assert.equal( summaries[ 0 ].made, 1 );
    assert.equal( summaries[ 0 ].pulse.length, 14 );
    assert.equal( summaries[ 0 ].pulse[ 13 ], 1 );
}

test( 'a project is as recent as its latest chat, and counts what Mila wrote in its chats', aProjectIsAsRecentAsItsLatestChat );

function allProjectsFilterAndSort()
{
    const state = workspace();

    assert.deepEqual( matchingProjects( state, 'kyoto', 'all', 'recent' ).map( ( summary ) => summary.project.id ), [ 'p-kyoto' ] );
    assert.deepEqual( matchingProjects( state, '', 'waiting', 'recent' ).map( ( summary ) => summary.project.id ), [ 'p-calc' ] );
    assert.deepEqual( matchingProjects( state, '', 'all', 'name' ).map( ( summary ) => summary.project.name ), [ 'Calculator app', 'Kyoto in November' ] );
    assert.deepEqual( listedChats( state, '' ).map( ( item ) => item.id ).sort(), [ 'c-cut', 'c-loose' ], 'the chats, each in no project' );
}

test( 'all projects are searched, filtered by state and sorted; the chats listed are those in no project', allProjectsFilterAndSort );

// AssistantMasterSession.md 4.2: where the person writes is the conversation's focus, never a new chat.
function theBarOnAProjectsPageGoesOnWithTheConversation()
{
    const elsewhere = reduce( reduce( workspace(), { type: 'turn.begin', turn_id: 't1', conversation_id: null } ),
        { type: 'place.open', place: 'project', project: 'p-kyoto' } );

    assert.equal( barMode( elsewhere ), 'continue' );
    assert.equal( barProject( elsewhere ), 'p-kyoto', 'the project is the focus' );

    const here = reduce( reduce( workspace( { project: 'p-kyoto' } ), { type: 'turn.begin', turn_id: 't1', conversation_id: null } ),
        { type: 'place.open', place: 'project', project: 'p-kyoto' } );

    assert.equal( barMode( here ), 'continue' );

    const overview = reduce( workspace( { project: 'p-kyoto' } ), { type: 'place.open', place: 'workspace' } );

    assert.equal( barMode( overview ), 'continue' );
    assert.equal( barProject( overview ), null );
}

test( 'the bar on a project\'s page goes on with the conversation, the project its focus', theBarOnAProjectsPageGoesOnWithTheConversation );

function aProjectOpensOnlyWhileItIsStored()
{
    const unknown = reduce( workspace(), { type: 'place.open', place: 'project', project: 'p-gone' } );

    assert.equal( unknown.place, 'workspace' );

    const open = reduce( workspace(), { type: 'place.open', place: 'project', project: 'p-kyoto' } );
    const gone = reduce( open, { type: 'projects.list', items: [ project( 'p-calc', 'Calculator app' ) ] } );

    assert.equal( open.place, 'project' );
    assert.equal( gone.place, 'projects' );
    assert.equal( gone.projectId, null );

    const made = reduce( workspace(), { type: 'project.made', id: 'p-kyoto' } );

    assert.equal( made.place, 'project' );
    assert.equal( made.projectId, 'p-kyoto' );
}

test( 'a project opens only while it is stored, and one just made opens', aProjectOpensOnlyWhileItIsStored );

function activitySaysWhatHappenedToProjectsAsTheyAreNamedNow()
{
    const state = reduce( workspace(), { type: 'activity.list', before: null, items: [
        { time: at( hour ), who: 'you', kind: 'chat.moved', conversation: 'c-trip', name: 'Chat c-trip', project: 'p-kyoto', from: 'p-calc' },
        { time: at( 2 * hour ), who: 'you', kind: 'project.made', project: 'p-gone', name: 'Old name' },
        { time: at( 3 * hour ), who: 'you', kind: 'project.deleted' } ] } );
    const events = activityDays( state, 'project' ).flatMap( ( day ) => day.events );

    assert.equal( events.length, 3 );
    assert.equal( events[ 0 ].to, 'Kyoto in November' );
    assert.equal( events[ 0 ].item.id, 'c-trip' );
    assert.equal( events[ 1 ].to, null );
    assert.equal( projectEventText( events[ 0 ].recorded, events[ 0 ].to, events[ 0 ].from ), 'Moved Chat c-trip from Calculator app to Kyoto in November' );
    assert.equal( projectEventText( events[ 1 ].recorded, null, null ), 'Made the project Old name' );
    assert.equal( projectEventText( events[ 2 ].recorded, null, null ), 'Deleted a project' );
    assert.equal( projectEventText( { kind: 'chat.moved' }, null, null ), 'Moved a chat' );
    assert.equal( projectEventText( { kind: 'project.folder_added', path: 'C:\\calc', access: 'read' }, 'Calc', null ), 'Gave Calc the folder calc, to read' );
    assert.equal( projectEventText( { kind: 'project.folder_changed', path: 'D:\\Trips\\Kyoto', from: 'C:\\Kyoto' }, 'Kyoto', null ),
        'Gave Kyoto the folder Kyoto, in place of the one Mila made' );
}

test( 'activity says what happened to projects, named as they are now, and nothing of what was deleted', activitySaysWhatHappenedToProjectsAsTheyAreNamedNow );

function searchPutsProjectsFirst()
{
    const results = searchResults( workspace(), 'calculator' );

    assert.equal( results[ 0 ].kind, 'project' );
    assert.equal( results[ 0 ].project.id, 'p-calc' );
}

test( 'search puts projects first', searchPutsProjectsFirst );

function aProjectsFolderIsReachedThroughTheProject()
{
    const state = reduce( workspace( { conversation: 'c-plan', project: 'p-calc', folder: 'C:\\calc', fromProject: true } ),
        { type: 'conversations.list', items: [ chat( 'c-plan', 'p-calc', { folder: 'C:\\calc', fromProject: true } ), chat( 'c-own', null, { folder: 'C:\\mine' } ) ] } );
    const reach = reachOverview( state );

    assert.deepEqual( reach.projectFolders.map( ( folder ) => [ folder.project.id, folder.path, folder.changes ] ), [ [ 'p-calc', 'C:\\calc', true ] ] );
    assert.deepEqual( reach.folders.map( ( folder ) => folder.path ), [ 'C:\\mine' ] );
}

test( 'a project\'s folder is listed under the project, not under each chat that holds it through the project', aProjectsFolderIsReachedThroughTheProject );

// ---- The mock, as the session answers ---------------------------------------------------------

function startMock()
{
    const clock = createClock( now );
    const events = [];
    const session = createMockSession( { scenario: 16, emit: ( message ) => events.push( message ), schedule: clock.schedule, cancel: clock.cancel, now: clock.now } );

    session.handle( { v: 1, type: 'ready' } );

    return { clock, events, session };
}

function latest( events, type )
{
    return events.filter( ( event ) => event.type === type ).at( -1 );
}

function theMockStartsWithThreeProjectsHoldingSomeChats()
{
    const { events } = startMock();
    const projects = latest( events, 'projects.list' ).items;
    const chats = latest( events, 'conversations.list' ).items;

    assert.equal( projects.length, 3 );
    assert.equal( chats.find( ( item ) => item.id === 'conversation-6' ).project, 'project-mock-calculator' );
    assert.equal( chats.find( ( item ) => item.id === 'conversation-2' ).project, null );
    assert.ok( latest( events, 'activity.list' ).items.length > 0 );
}

test( 'scenario 16 starts with three projects holding some of the chats', theMockStartsWithThreeProjectsHoldingSomeChats );

/** A message written in @p project, or in the Workspace for null: the focus it carries (AssistantMasterSession.md 4.2). */
function writeIn( session, project, text = 'What is next?' )
{
    session.handle( { v: 1, type: 'turn.send', stream_id: 'stream-1', text, attachment_ids: [], focus: project } );
}

function aChatBegunInAProjectHoldsItsRootAtItsAccess()
{
    const { events, session } = startMock();

    session.handle( { v: 1, type: 'conversation.new', project: 'project-mock-calculator' } );
    assert.equal( latest( events, 'session.state' ).project, null, 'a new chat is in no project, whatever an older page asks' );

    writeIn( session, 'project-mock-calculator' );

    const state = latest( events, 'session.state' );

    assert.equal( state.project, 'project-mock-calculator' );
    assert.equal( state.folder, 'C:\\Users\\you\\Projects\\calc' );
    assert.equal( state.folder_access, 'read_write' );
    assert.equal( state.folder_from_project, true );

    session.handle( { v: 1, type: 'project.update', id: 'project-mock-calculator', root: { access: 'read' } } );

    assert.equal( latest( events, 'session.state' ).folder, 'C:\\Users\\you\\Projects\\calc' );
    assert.equal( latest( events, 'session.state' ).folder_access, 'read', 'the chat is narrowed with its project' );
}

test( 'a message written in a project gives the conversation its folder at its access, narrowed with the project', aChatBegunInAProjectHoldsItsRootAtItsAccess );

// AssistantProjects.md 7.1 (Todd, 2026-12-01): a conversation in a project is a session, and until Mila or the person
// names it the head says so, with the start of the person's first message beside it.
function anUnnamedSessionSaysSoWithTheStartOfThePersonsFirstMessage()
{
    assert.equal( unnamedTitle( true ), 'New chat', 'a chat is a chat, in a project or none' );
    assert.equal( unnamedTitle( false ), 'New chat' );

    const transcript = [ { kind: 'info', text: 'Loaded' },
        { kind: 'user', text: '\n  Try again to finish this project: build it, run it, and make the first commit. The last attempt stopped.\n# Review' } ];
    const hint = titleHint( transcript );

    assert.ok( hint.startsWith( 'Try again to finish this project' ), hint );
    assert.ok( hint.endsWith( '…' ) && hint.length <= 72, 'a long first line is cut: ' + hint );
    assert.equal( titleHint( [ { kind: 'user', text: 'Short question' } ] ), 'Short question' );
    assert.equal( titleHint( [] ), '', 'no hint before the person has written' );
}

test( 'an unnamed session says so, with the start of the person\'s first message', anUnnamedSessionSaysSoWithTheStartOfThePersonsFirstMessage );

// AssistantProjects.md 2.1: the folder Mila made may be changed; one the person gave may not.
function theFolderMilaMadeIsChangedBesideOneThePersonGaveWhichIsNot()
{
    const { events, session } = startMock();

    writeIn( session, 'project-mock-kyoto' );
    session.handle( { v: 1, type: 'project.update', id: 'project-mock-kyoto', root: { path: 'D:\\Trips\\Kyoto' } } );

    const kyoto = latest( events, 'projects.list' ).items.find( ( item ) => item.id === 'project-mock-kyoto' );

    assert.deepEqual( kyoto.root, { path: 'D:\\Trips\\Kyoto', access: 'read_write' } );
    assert.equal( latest( events, 'session.state' ).folder, 'D:\\Trips\\Kyoto', 'the open chat holds the folder chosen' );

    session.handle( { v: 1, type: 'project.update', id: 'project-mock-calculator', root: { path: 'D:\\elsewhere' } } );

    assert.match( latest( events, 'error' ).text, /Only the folder Mila made/ );
    assert.equal( latest( events, 'projects.list' ).items.find( ( item ) => item.id === 'project-mock-calculator' ).root.path,
        'C:\\Users\\you\\Projects\\calc' );
}

test( 'the folder Mila made for a project is changed, and one the person gave is not', theFolderMilaMadeIsChangedBesideOneThePersonGaveWhichIsNot );

function aProjectMadeWithNoFolderChosenIsGivenOneNamedForIt()
{
    const { events, session } = startMock();

    session.handle( { v: 1, type: 'project.new', name: 'Garden' } );
    session.handle( { v: 1, type: 'project.new', name: 'Garden' } );
    session.handle( { v: 1, type: 'project.new', name: 'Shed', root: 'D:\\Shed' } );

    const roots = latest( events, 'projects.list' ).items.map( ( item ) => item.root );

    assert.ok( roots.some( ( root ) => root.path === 'C:\\Users\\you\\Documents\\Mila\\Garden' && root.made === true ) );
    assert.ok( roots.some( ( root ) => root.path === 'C:\\Users\\you\\Documents\\Mila\\Garden 2' ) );
    assert.ok( roots.some( ( root ) => root.path === 'D:\\Shed' && root.made === undefined ), 'a folder the person chose was not made by Mila' );
}

test( 'a project made with no folder chosen is given one named for it, and one chosen is kept', aProjectMadeWithNoFolderChosenIsGivenOneNamedForIt );

function theFocusMovesAndTheConversationStays()
{
    const { clock, events, session } = startMock();

    writeIn( session, 'project-mock-llms' );

    const there = latest( events, 'session.state' );

    assert.equal( there.folder, 'C:\\Users\\you\\Notes\\llms' );
    assert.equal( there.folder_access, 'read' );
    assert.equal( there.folder_from_project, true );

    // The scenario's reply asks for a folder; stopped, the conversation waits for the next message.
    clock.run();
    session.handle( { v: 1, type: 'turn.stop', stream_id: 'stream-1' } );
    clock.run();
    writeIn( session, null, 'And in general?' );

    const back = latest( events, 'session.state' );

    assert.equal( back.project, null );
    assert.equal( back.folder, null, 'the project\'s folder goes with it' );

    // A chat has one context: written in the Workspace, a new chat begins there, the project's kept in it (Todd, 2026-12-15).
    const chats = latest( events, 'conversations.list' ).items;

    assert.notEqual( back.streams[ 0 ].conversation_id, there.streams[ 0 ].conversation_id, 'a new chat' );
    assert.equal( chats.find( ( item ) => item.id === there.streams[ 0 ].conversation_id ).project, 'project-mock-llms' );
}

test( 'the focus moves from a project to the Workspace, and what is written there begins a chat there', theFocusMovesAndTheConversationStays );

function aProjectIsMadeAndDeletedKeepingItsChats()
{
    const { events, session } = startMock();

    session.handle( { v: 1, type: 'project.new', name: '  Garden  ', purpose: 'Beds and seeds' } );

    const made = latest( events, 'project.made' ).id;

    assert.equal( latest( events, 'projects.list' ).items.find( ( item ) => item.id === made ).name, 'Garden' );

    // A chat stored in a project before chats were in none comes back to no project with it.
    session.handle( { v: 1, type: 'project.delete', id: 'project-mock-calculator', conversations: 'keep' } );
    session.handle( { v: 1, type: 'project.delete', id: made, conversations: 'keep' } );

    const chats = latest( events, 'conversations.list' ).items;
    const activity = latest( events, 'activity.list' ).items;

    assert.equal( chats.find( ( item ) => item.id === 'conversation-6' ).project, null );
    assert.ok( !latest( events, 'projects.list' ).items.some( ( item ) => item.id === made ) );
    assert.ok( activity.some( ( event ) => event.kind === 'project.deleted' ) );
    assert.ok( !JSON.stringify( activity ).includes( 'Garden' ) );
}

test( 'a project is made and deleted keeping its chats, its name forgotten', aProjectIsMadeAndDeletedKeepingItsChats );

function aProjectWithNoNameIsRefused()
{
    const { events, session } = startMock();

    session.handle( { v: 1, type: 'project.new', name: '   ' } );

    assert.equal( latest( events, 'error' ).text, 'A project needs a name.' );
    assert.equal( latest( events, 'projects.list' ).items.length, 3 );
}

test( 'a project with no name is refused', aProjectWithNoNameIsRefused );

// The project the person is in is the one shown, or the open chat's (AssistantInterface.md 4.1).
function theProjectHereIsTheOneShownOrTheOpenChats()
{
    const state = { ...workspace(), place: 'chat', conversationId: 'c-trip' };

    assert.equal( projectHere( state ), 'p-kyoto' );
    assert.equal( projectHere( { ...state, place: 'project', projectId: 'p-calc' } ), 'p-calc' );
    assert.equal( projectHere( { ...state, place: 'workspace' } ), null );
}

test( 'the project here is the one shown, or the open chat\'s', theProjectHereIsTheOneShownOrTheOpenChats );
function aProjectsFilesAreMilasEachPathOnceNewestFirst()
{
    const files = [ { path: 'main.cpp', tool: 'write_file', time: at( 3 * hour ) }, { path: 'CMakeLists.txt', tool: 'write_file', time: at( 2 * hour ) } ];
    const later = [ { path: 'main.cpp', tool: 'edit_file', time: at( 1 * hour ) } ];
    const state = apply( [
        sessionState( {} ),
        { type: 'projects.list', items: [ project( 'p-hello', 'Hello World' ) ] },
        { type: 'conversations.list', items: [ chat( 'c-first', 'p-hello', { wrote: files } ), chat( 'c-second', 'p-hello', { wrote: later } ),
            chat( 'c-loose', null, { wrote: [ { path: 'notes.md', tool: 'write_file', time: at( hour ) } ] } ) ] } ] );

    const listed = projectFiles( state, 'p-hello' );

    assert.deepEqual( listed.map( ( entry ) => [ entry.path, entry.item.id ] ), [ [ 'main.cpp', 'c-second' ], [ 'CMakeLists.txt', 'c-first' ] ] );
}

test( 'the files Mila wrote in a project are each path once at its latest write', aProjectsFilesAreMilasEachPathOnceNewestFirst );

// ---- The tree of projects (AssistantWorkspaceNodes.md 5) --------------------------------------

function nested()
{
    const health = project( 'p-health', 'Health' );
    const running = { ...project( 'p-running', 'Running' ), within: 'p-health' };
    const marathon = { ...project( 'p-marathon', 'Marathon' ), within: 'p-running' };
    const orphan = { ...project( 'p-orphan', 'Orphan' ), within: 'p-deleted' };

    return apply( [ sessionState( {} ), { type: 'projects.list', items: [ health, running, marathon, orphan ] } ] );
}

function aProjectNamesWhatHoldsItAndWhatItHolds()
{
    const state = nested();

    assert.equal( projectHolder( state, 'p-running' ).id, 'p-health' );
    assert.equal( projectHolder( state, 'p-health' ), null );
    assert.equal( projectHolder( state, 'p-orphan' ), null, 'a within naming no stored project is the Workspace' );
    assert.deepEqual( projectsWithin( state, 'p-health' ).map( ( item ) => item.id ), [ 'p-running' ] );
    assert.deepEqual( projectsWithin( state, null ).map( ( item ) => item.id ), [ 'p-health', 'p-orphan' ] );
    assert.deepEqual( placesForProject( state, 'p-health' ).map( ( item ) => item.id ), [ 'p-orphan' ],
        'a project was offered a place within itself or a project it holds' );
    assert.deepEqual( placesForProject( state, 'p-marathon' ).map( ( item ) => item.id ), [ 'p-health', 'p-running', 'p-orphan' ] );
}

test( 'a project names what holds it and what it holds, and is offered no place within itself', aProjectNamesWhatHoldsItAndWhatItHolds );

function aPlacementSaysWhereTheProjectWent()
{
    assert.equal( projectEventText( { kind: 'project.placed', within: 'p-health', within_name: 'Health' }, 'Running', null ),
        'Placed Running within Health' );
    assert.equal( projectEventText( { kind: 'project.placed', within: null, from_within: 'p-health' }, 'Running', null ),
        'Moved Running to the Workspace' );
    assert.equal( projectEventText( { kind: 'project.placed', within: null, because: 'holder_removed' }, 'Running', null ),
        'Moved Running to the Workspace, since the project holding it went' );
    assert.equal( projectEventText( { kind: 'project.placed', within: 'p-x' }, 'Running', null ), 'Placed Running within another project' );
}

test( 'a placement says where the project went', aPlacementSaysWhereTheProjectWent );

function theMockPlacesAProjectAndRefusesALoop()
{
    const { events, session } = startMock();

    session.handle( { v: 1, type: 'project.update', id: 'project-mock-kyoto', within: 'project-mock-llms' } );

    let listed = latest( events, 'projects.list' ).items;

    assert.equal( listed.find( ( item ) => item.id === 'project-mock-kyoto' ).within, 'project-mock-llms' );

    const placed = latest( events, 'activity.list' ).items.find( ( item ) => item.kind === 'project.placed' );

    assert.equal( placed.within_name, listed.find( ( item ) => item.id === 'project-mock-llms' ).name );

    const errors = events.filter( ( event ) => event.type === 'error' ).length;

    session.handle( { v: 1, type: 'project.update', id: 'project-mock-llms', within: 'project-mock-kyoto' } );

    assert.equal( events.filter( ( event ) => event.type === 'error' ).length, errors + 1 );
    assert.match( latest( events, 'error' ).text, /is within this one/ );
    listed = latest( events, 'projects.list' ).items;
    assert.equal( listed.find( ( item ) => item.id === 'project-mock-llms' ).within ?? null, null, 'a loop was made' );

    session.handle( { v: 1, type: 'project.update', id: 'project-mock-kyoto', within: null } );

    assert.equal( latest( events, 'projects.list' ).items.find( ( item ) => item.id === 'project-mock-kyoto' ).within, null );
}

test( 'the mock places a project within another, refuses a loop, and moves it back to the Workspace', theMockPlacesAProjectAndRefusesALoop );

function deletingAProjectMovesTheProjectsItHoldsToWhereItWas()
{
    const { events, session } = startMock();

    session.handle( { v: 1, type: 'project.update', id: 'project-mock-llms', within: 'project-mock-calculator' } );
    session.handle( { v: 1, type: 'project.update', id: 'project-mock-kyoto', within: 'project-mock-llms' } );
    session.handle( { v: 1, type: 'project.delete', id: 'project-mock-llms', conversations: 'keep' } );

    const listed = latest( events, 'projects.list' ).items;

    assert.equal( listed.length, 2 );
    assert.equal( listed.find( ( item ) => item.id === 'project-mock-kyoto' ).within, 'project-mock-calculator',
        'a project held by the deleted one went with it, or to the Workspace' );

    const moved = latest( events, 'activity.list' ).items.filter( ( item ) => item.kind === 'project.placed' && item.because === 'holder_removed' );

    assert.equal( moved.length, 1 );
    assert.equal( moved[ 0 ].from_within, null, 'the deleted project is still named' );
    assert.equal( moved[ 0 ].from_within_name, undefined );
}

test( 'deleting a project moves the projects it holds to where it was, and forgets it', deletingAProjectMovesTheProjectsItHoldsToWhereItWas );

// A project's Sessions are each chat's work in it (AssistantMasterSession.md 4.3): a chat that changed something there
// is listed with the session's own time, files and Mila's summary, one that only read it is not, and its row opens the
// chat it came from.
function aProjectsSessionsAreTheChatsThatWorkedInIt()
{
    const frogs = { id: 'p-frogs', name: 'Frogs', purpose: '', instructions: '', created: at( 10 * hour ), updated: at( 10 * hour ) };
    const worked = { id: 'c-1', title: 'Frog notes', project: null, named: true, updated: at( hour ), reply_start: 'About the trip...',
        wrote: [ { path: 'notes.md' }, { path: 'trip.md' } ], sessions: [ { project: 'p-frogs', started: at( 3 * hour ),
            updated: at( 2 * hour ), wrote: [ { path: 'notes.md', tool: 'write_file', time: at( 2 * hour ), disk: 'same' } ],
            commands: 2, app: false, progress: null, summary: null, summary_exposed: false } ] };
    const summarized = { id: 'c-2', title: 'Pond', project: null, named: true, updated: at( 5 * hour ), wrote: [],
        sessions: [ { project: 'p-frogs', started: at( 6 * hour ), updated: at( 5 * hour ), wrote: [], commands: 0, app: true,
            progress: null, summary: 'Wrote the pond app.', summary_exposed: false } ] };
    const looked = { id: 'c-3', title: 'Just asking', project: null, named: true, updated: at( 0.5 * hour ), wrote: [], sessions: [] };
    const state = apply( [ { type: 'projects.list', items: [ frogs ] }, { type: 'conversations.list', items: [ worked, summarized, looked ] } ] );

    const sessions = projectChats( state, 'p-frogs' );

    assert.deepEqual( sessions.map( ( item ) => item.id ), [ 'c-1', 'c-2' ], 'a chat that only read the project left none' );
    assert.equal( sessions[ 0 ].updated, at( 2 * hour ), 'the session\'s own time, not the chat\'s' );
    assert.deepEqual( sessions[ 0 ].wrote.map( ( file ) => file.path ), [ 'notes.md' ], 'the files written in the project' );
    assert.equal( sessions[ 0 ].reply_start, 'Wrote 1 file, ran 2 commands', 'what its records prove, with no summary' );
    assert.equal( sessions[ 1 ].reply_start, 'Wrote the pond app.', 'Mila\'s summary from the chat\'s end' );
    assert.equal( sessions[ 0 ].project, 'p-frogs' );
    assert.equal( projectSummaries( state ).find( ( summary ) => summary.project.id === 'p-frogs' ).chats.length, 2 );
}

test( 'a project\'s sessions are the chats that worked in it, with what each left', aProjectsSessionsAreTheChatsThatWorkedInIt );

// The mock reads a chat's project sessions as the session does: a change in a project is a session of it, a read is not.
function theMockReadsProjectSessionsFromCalls()
{
    const call = ( name, project, path ) => ( { call_id: 'c-' + name, name, arguments: JSON.stringify( { path } ), decision: null,
        result: 'Done.', is_error: false, project, time: at( hour ) } );
    const conversation = { messages: [ { role: 'assistant', content: 'Done.', tool_calls: [ call( 'read_file', 'p-read', 'a.md' ),
        call( 'write_file', 'p-frogs', 'notes.md' ) ] } ], project_sessions: { 'p-frogs': { summary: 'Wrote the notes.' } } };

    assert.deepEqual( summarizeConversation( conversation ).sessions.map( ( session ) => [ session.project, session.summary ] ),
        [ [ 'p-read', null ], [ 'p-frogs', 'Wrote the notes.' ] ] );

    // A message written with a project in focus joins it before any call there (Todd, 2026-12-15).
    const asked = { messages: [ { role: 'user', content: 'What do whales eat?', tool_calls: null, focus: 'p-whales' } ] };

    assert.deepEqual( summarizeConversation( asked ).sessions.map( ( session ) => session.project ), [ 'p-whales' ] );
}

test( 'the mock joins a chat to every project it talked in, a read and a message in focus included', theMockReadsProjectSessionsFromCalls );
