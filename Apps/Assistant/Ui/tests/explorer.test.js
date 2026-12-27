// The Project Explorer (AssistantProjects.md 4): which root it shows, a written path as the root's own, Mila's files
// marked, the tree as the session lists it, and the mock's answers, which stand in for the session's.

import { test } from 'node:test';
import assert from 'node:assert/strict';

import { createInitialState, reduce, explorerRoot, pathInRoot, milaFilesInRoot, treeKey, stepStartBlock, gitStatusOf } from '../state.js';
import { nameProblem, listedEntries } from '../views/explorer.js';
import { planRows, sessionDetails } from '../format.js';
import { createMockSession } from '../mock/session.js';
import { createClock } from './clock.js';

const now = Date.UTC( 2026, 10, 29, 15, 0, 0 );

function apply( messages, state = createInitialState() )
{
    for ( const message of messages )
        state = reduce( state, message );

    return state;
}

function sessionState( fields )
{
    const stream = { stream_id: 's', parent_stream_id: null, conversation_id: fields.conversation ?? null, busy: false };

    return { type: 'session.state', model: 'm', busy: false, project: fields.project ?? null, folder: fields.folder ?? null,
        folder_access: fields.access ?? ( fields.folder ? 'read' : null ), folder_from_project: fields.fromProject ?? false, streams: [ stream ] };
}

const calc = { v: 1, id: 'p-calc', name: 'Calculator app', purpose: '', instructions: '', root: { path: 'C:\\Users\\you\\calc', access: 'read_write' },
    created: new Date( now ).toISOString(), updated: new Date( now ).toISOString() };

function chat( id, project, wrote )
{
    return { id, title: 'Chat ' + id, created: new Date( now ).toISOString(), updated: new Date( now ).toISOString(), model: 'm', folder: null,
        project, folder_from_project: project !== null, progress: null, finish: 'stop', reply_start: 'Hello', wrote: wrote ?? [], sent: [] };
}

test( 'a written path is the root\'s own, with / between its parts, and one outside the root is none', () =>
{
    assert.equal( pathInRoot( 'C:\\Users\\you\\calc', 'src\\main.cpp' ), 'src/main.cpp' );
    assert.equal( pathInRoot( 'C:\\Users\\you\\calc', 'C:/users/YOU/calc/a/b.txt' ), 'a/b.txt' );
    assert.equal( pathInRoot( 'C:\\Users\\you\\calc\\', './notes.md' ), 'notes.md' );
    assert.equal( pathInRoot( '/home/you/calc', '/home/you/calc/x/' ), 'x' );
    assert.equal( pathInRoot( '/home/you/calc', '/etc/passwd' ), null );
    assert.equal( pathInRoot( '/home/you/calc', '../other/x' ), null );
    assert.equal( pathInRoot( '/home/you/calc', '' ), null );
} );

test( 'the explorer shows the project of the place shown, and nothing outside a project', () =>
{
    const base = apply( [ sessionState( {} ), { type: 'projects.list', items: [ calc ] },
        { type: 'conversations.list', items: [ chat( 'c-calc', 'p-calc' ), chat( 'c-loose', null ) ] } ] );

    assert.equal( explorerRoot( base ), null, 'the workspace shows no files' );

    const page = { ...base, place: 'project', projectId: 'p-calc' };

    assert.deepEqual( explorerRoot( page ), { key: 'project:p-calc', request: { project: 'p-calc' }, project: 'p-calc', name: 'Calculator app',
        path: 'C:\\Users\\you\\calc', access: 'read_write' } );

    const inChat = apply( [ sessionState( { conversation: 'c-calc', project: 'p-calc', folder: 'C:\\Users\\you\\calc', fromProject: true } ) ],
        { ...base, place: 'chat', conversationId: 'c-calc' } );

    assert.equal( explorerRoot( inChat ).key, 'project:p-calc' );

    const loose = apply( [ sessionState( { conversation: 'c-loose', folder: 'D:\\Notes\\llms', access: 'read' } ) ],
        { ...base, place: 'chat', conversationId: 'c-loose' } );

    // A chat in no project shows none, even with a folder of its own (walk 17, 2026-11-29).
    assert.equal( explorerRoot( loose ), null );
} );

test( 'the files Mila wrote are found by their path in the root, the latest write\'s chat first', () =>
{
    const state = apply( [ sessionState( {} ), { type: 'projects.list', items: [ calc ] },
        { type: 'conversations.list', items: [
            chat( 'c-old', 'p-calc', [ { path: 'src\\main.cpp', tool: 'write_file', time: new Date( now - 7200000 ).toISOString() } ] ),
            chat( 'c-new', 'p-calc', [ { path: 'C:\\Users\\you\\calc\\src\\main.cpp', tool: 'edit_file', time: new Date( now - 60000 ).toISOString() },
                { path: 'D:\\elsewhere.txt', tool: 'write_file', time: new Date( now ).toISOString() } ] ) ] } ] );
    const mila = milaFilesInRoot( state, explorerRoot( { ...state, place: 'project', projectId: 'p-calc' } ) );

    assert.deepEqual( Array.from( mila.keys() ), [ 'src/main.cpp' ] );
    assert.equal( mila.get( 'src/main.cpp' ).conversation, 'c-new' );
} );

test( 'a folder\'s pages join, another root\'s listing starts the tree again, and a change is kept for the explorer to read again', () =>
{
    const page = ( start, names, total ) => ( { type: 'project.tree_listed', project: 'p-calc', path: '', start, total, ignored: false, problem: null,
        entries: names.map( ( name ) => ( { name, kind: 'file', ignored: false, exact: true } ) ) } );
    let state = apply( [ page( 0, [ 'a', 'b' ], 3 ), page( 2, [ 'c' ], 3 ) ] );

    assert.equal( state.tree.key, 'project:p-calc' );
    assert.deepEqual( state.tree.folders[ '' ].entries.map( ( entry ) => entry.name ), [ 'a', 'b', 'c' ] );

    state = reduce( state, { type: 'project.tree_changed', project: 'p-calc', paths: [ '', 'src' ] } );

    assert.equal( state.tree.changed.serial, 1 );
    assert.deepEqual( state.tree.changed.paths, [ '', 'src' ] );
    assert.equal( reduce( state, { type: 'project.tree_changed', project: 'other', paths: [ '' ] } ), state );

    state = reduce( state, { type: 'project.file_done', project: 'p-calc', action: 'rename', path: 'a', name: 'b', problem: 'There is already something called b there.' } );

    assert.equal( state.tree.done.problem, 'There is already something called b there.' );
    assert.equal( reduce( state, { type: 'project.file_action', project: 'p-calc' } ).tree.done, null );

    state = reduce( state, { type: 'project.tree_listed', project: 'p-trip', path: '', start: 0, total: 0, entries: [], ignored: false, problem: null } );

    assert.equal( state.tree.key, 'project:p-trip' );
    assert.deepEqual( Object.keys( state.tree.folders ), [ '' ] );
    assert.equal( treeKey( {} ), null );
    assert.equal( treeKey( { conversation: 'c-loose' } ), null, 'only a project has a tree' );
} );

test( 'a name the person types is one name, not a path', () =>
{
    assert.equal( nameProblem( 'notes' ), null );

    for ( const refused of [ '', 'a/b', 'a\\b', '.', '..' ] )
        assert.notEqual( nameProblem( refused ), null, refused );
} );

test( 'the mock lists a project\'s folder, makes a folder and renames, and opens a file, as the session does', () =>
{
    const clock = createClock( now );
    const events = [];
    const session = createMockSession( { scenario: 17, emit: ( message ) => events.push( message ), schedule: clock.schedule, cancel: clock.cancel, now: clock.now } );

    session.handle( { type: 'ready' } );
    clock.run();

    const listed = events.find( ( event ) => event.type === 'projects.list' );
    const project = listed.items.find( ( item ) => item.root !== null && item.root.access === 'read_write' );
    const last = ( type ) => events.filter( ( event ) => event.type === type ).at( -1 );

    session.handle( { type: 'project.tree', project: project.id, path: '', start: 0, ignored: false } );

    const root = last( 'project.tree_listed' );

    assert.equal( root.problem, null );
    assert.equal( root.entries[ 0 ].kind, 'folder', 'folders first' );
    assert.ok( !root.entries.some( ( entry ) => entry.name === '__pycache__' ), 'ignored folders are left out' );

    session.handle( { type: 'project.tree', project: project.id, path: '', start: 0, ignored: true } );
    assert.ok( last( 'project.tree_listed' ).entries.some( ( entry ) => entry.name === '__pycache__' && entry.ignored ) );

    session.handle( { type: 'project.file_action', project: project.id, action: 'new_folder', path: '', name: 'notes' } );
    assert.equal( last( 'project.file_done' ).problem, null );
    assert.deepEqual( last( 'project.tree_changed' ).paths, [ '' ] );

    session.handle( { type: 'project.file_action', project: project.id, action: 'rename', path: 'README.md', name: 'notes' } );
    assert.notEqual( last( 'project.file_done' ).problem, null, 'nothing is overwritten' );

    session.handle( { type: 'project.file_open', project: project.id, path: 'README.md' } );

    const opened = last( 'creation.loaded' );

    assert.equal( opened.creation.kind, 'root_file' );
    assert.equal( opened.content_kind, 'markdown' );
} );

// 2026-12-08: the person's git status only, not Mila's History -- marked only where the root is their repository.
test( 'the person\'s git status marks a file modified or new, in the root shown alone, whatever the case of its path', () =>
{
    const listed = apply( [ { type: 'project.git_status_listed', project: 'p-calc', repository: true, problem: null,
        files: { 'src/Main.cpp': 'modified', 'notes.md': 'new', 'odd.txt': 'conflicted' } } ] );

    assert.equal( gitStatusOf( listed, 'project:p-calc', 'src/main.cpp' ), 'modified' );
    assert.equal( gitStatusOf( listed, 'project:p-calc', 'notes.md' ), 'new' );
    assert.equal( gitStatusOf( listed, 'project:p-calc', 'odd.txt' ), null, 'only modified and new are marks' );
    assert.equal( gitStatusOf( listed, 'project:p-calc', 'README.md' ), null );
    assert.equal( gitStatusOf( listed, 'project:p-other', 'notes.md' ), null, 'another root\'s status is not this one\'s' );

    const none = apply( [ { type: 'project.git_status_listed', project: 'p-calc', repository: false, files: { 'notes.md': 'new' }, problem: null } ], listed );

    assert.equal( gitStatusOf( none, 'project:p-calc', 'notes.md' ), null, 'a root that is not their repository shows no marks' );
    assert.equal( gitStatusOf( createInitialState(), 'project:p-calc', 'notes.md' ), null );
} );

test( 'the mock answers a project\'s git status, and a file renamed in the explorer is new under its name', () =>
{
    const clock = createClock( now );
    const events = [];
    const session = createMockSession( { scenario: 17, emit: ( message ) => events.push( message ), schedule: clock.schedule, cancel: clock.cancel, now: clock.now } );

    session.handle( { type: 'ready' } );
    clock.run();

    const project = events.find( ( event ) => event.type === 'projects.list' ).items.find( ( item ) => item.root !== null && item.root.access === 'read_write' );
    const last = () => events.filter( ( event ) => event.type === 'project.git_status_listed' ).at( -1 );

    session.handle( { type: 'project.git_status', project: project.id } );

    assert.equal( last().repository, true );
    assert.equal( last().files[ 'calc.py' ], 'modified' );

    session.handle( { type: 'project.file_action', project: project.id, action: 'rename', path: 'calc.py', name: 'calculator.py' } );
    session.handle( { type: 'project.git_status', project: project.id } );

    assert.equal( last().files[ 'calculator.py' ], 'new' );
    assert.equal( last().files[ 'calc.py' ], undefined );
} );

// A project has one plan, listed once under the project and folded by default; a step that opens nothing is not drawn as if
// it did. A chat opens to what waits for the person of it, and never to its commands or files.
test( 'a project shows its plan folded, and a step opens once it has begun and its chat is stored', () =>
{
    const plan = { id: 'plan-1', conversation: 'conversation-1', steps: [ { text: 'Write the sources', status: 'done' },
        { text: 'Build', status: 'in_progress' }, { text: 'Commit', status: 'pending' } ] };

    assert.deepEqual( planRows( plan ).map( ( row ) => [ row.text, row.toggle, row.open ] ), [ [ 'Plan · 1 of 3 done', 'plan', false ] ] );

    const open = planRows( plan, true );

    assert.deepEqual( open.map( ( row ) => row.text ), [ 'Plan · 1 of 3 done', 'Write the sources', 'Build', 'Commit' ],
        'a step is its words; its mark is drawn from its status' );
    assert.deepEqual( open.slice( 1 ).map( ( row ) => [ row.step, row.status, row.opens ] ),
        [ [ 0, 'done', true ], [ 1, 'in_progress', true ], [ 2, 'pending', false ] ] );
    assert.ok( planRows( plan, true, false ).slice( 1 ).every( ( row ) => !row.opens ), 'its chat was deleted, so there is nowhere to open' );
} );

test( 'a chat shows the note it left waiting, and nothing else', () =>
{
    const project = { id: 'project-1', waiting: { id: 'note-1', derived_from: [ { conversation: 'conversation-1' } ] } };
    const own = sessionDetails( { id: 'conversation-1', plan: [ { text: 'Build', status: 'done' } ], wrote: [ { path: 'hello.cppm' } ] }, project );

    assert.deepEqual( own.map( ( row ) => [ row.text, row.note ] ), [ [ 'Note waiting for you', true ] ] );
    assert.deepEqual( sessionDetails( { id: 'conversation-2', commands: { ran: 3, failed: 2, latest: [] } }, project ), [] );
} );

function planCall( id, name, args, fields = {} )
{
    return { kind: 'tool', id, name, arguments: JSON.stringify( args ), result: 'ok', isError: false, decision: 'allow_once', ...fields };
}

// 2026-12-01: a plan's step number led nowhere in the session.
test( 'a step begins at the proposal for the first, else at the first mark that finishes the one before it or passes it', () =>
{
    const transcript = [
        { kind: 'user', id: 'u1' },
        { kind: 'assistant', id: 't1', blocks: [
            planCall( 't1:old', 'propose_plan', { steps: 'An old plan' } ),
            planCall( 't1:p', 'propose_plan', { steps: 'One\nTwo\nThree\nFour' } ),
            { kind: 'answer', id: 't1:a', text: 'Working' },
            planCall( 't1:bad', 'update_step', { step: 1, status: 'done' }, { isError: true } ),
            planCall( 't1:u1', 'update_step', { step: 1, status: 'in_progress' } ),
            planCall( 't1:u2', 'update_step', { step: 1, status: 'done' } ) ] },
        { kind: 'assistant', id: 't2', blocks: [
            planCall( 't2:u3', 'update_step', { step: 3, status: 'done' } ) ] } ];

    assert.equal( stepStartBlock( transcript, 0 ), 't1:p', 'the plan the session holds is the latest proposed' );
    assert.equal( stepStartBlock( transcript, 1 ), 't1:u2', 'step 1 finished started step 2; a failed mark marked nothing' );
    assert.equal( stepStartBlock( transcript, 2 ), 't2:u3', 'step 3 marked closed step 2, so step 3 began there' );
    assert.equal( stepStartBlock( transcript, 3 ), 't2:u3', 'step 3 done started step 4' );
    assert.equal( stepStartBlock( [ { kind: 'user', id: 'u1' } ], 0 ), null, 'no proposal, nowhere to open' );

    const declined = [ { kind: 'assistant', id: 't1', blocks: [ planCall( 't1:p', 'propose_plan', { steps: 'One' }, { decision: 'deny' } ) ] } ];

    assert.equal( stepStartBlock( declined, 0 ), null, 'a declined proposal is no plan' );
} );

test( 'the project\'s App and Data folders are Mila\'s: left out of the project\'s top level only', () =>
{
    const entries = [ { name: 'App', kind: 'folder' }, { name: 'Data', kind: 'folder' }, { name: 'spending.csv', kind: 'file' } ];

    assert.deepEqual( listedEntries( '', entries ).map( ( entry ) => entry.name ), [ 'spending.csv' ] );
    assert.equal( listedEntries( 'Notes', entries ).length, 3, 'App and Data folders deeper down are the person\'s own' );
    assert.equal( listedEntries( '', [ { name: 'App', kind: 'file' } ] ).length, 1, 'a file named App is shown' );
} );
