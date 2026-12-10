// The Workspace Explorer (AssistantWorkspaceNodes.md 5.1, Todd, 2026-12-10): a tree of the Workspace, its Projects held
// within one another and its Chats as one row; a click previews a project in the pane without going into it.

import { test } from 'node:test';
import assert from 'node:assert/strict';
import { workspaceTreeRows, defaultOpen, readOpen, holdersOf, workspaceExplorerShown } from '../views/workspace-explorer.js';
import { createInitialState, reduce, projectHere, previewedProject } from '../state.js';

function workspace( change = {} )
{
    return {
        ...createInitialState(),
        setupStep: 'done',
        projects: [
            { id: 'p-health', name: 'Health', within: null },
            { id: 'p-run', name: 'Running', within: 'p-health' },
            { id: 'p-sleep', name: 'sleep', within: 'p-health' },
            { id: 'p-trail', name: 'Trail races', within: 'p-run' },
            { id: 'p-app', name: 'Calculator app', within: null }
        ],
        conversations: [
            { id: 'c-1', title: 'Greetings', project: null, updated: '2026-12-10T10:00:00Z' },
            { id: 'c-2', title: 'Kyoto', project: null, updated: '2026-12-09T10:00:00Z' },
            { id: 'c-3', title: 'Plan a 10K', project: 'p-run', updated: '2026-12-08T10:00:00Z' }
        ],
        ...change
    };
}

const shape = ( rows ) => rows.map( ( row ) => '  '.repeat( row.depth ) + row.label + ( row.count === null ? '' : ' ' + row.count )
    + ( row.current ? ' *' : '' ) );

// No counts on Projects or Chats (Todd's review, 2026-12-10).
test( 'the tree is the Workspace, its projects by name under Projects, then Chats as one row, with no counts', () =>
{
    assert.deepEqual( shape( workspaceTreeRows( workspace(), defaultOpen() ) ),
        [ 'Workspace *', '  Projects', '    Calculator app', '    Health', '  Chats' ] );
} );

test( 'a project opens to the projects within it, at every depth, and closed hides them', () =>
{
    const open = new Set( [ 'workspace', 'projects', 'project:p-health', 'project:p-run' ] );
    const rows = workspaceTreeRows( workspace(), open );

    assert.deepEqual( shape( rows ),
        [ 'Workspace *', '  Projects', '    Calculator app', '    Health', '      Running', '        Trail races', '      sleep', '  Chats' ] );
    assert.equal( rows.find( ( row ) => row.id === 'p-health' ).expandable, true );
    assert.equal( rows.find( ( row ) => row.id === 'p-app' ).expandable, false, 'a project holding none has no arrow' );

    assert.deepEqual( shape( workspaceTreeRows( workspace(), new Set( [ 'projects' ] ) ) ), [ 'Workspace *' ],
        'the Workspace closed, nothing under it shows' );
} );

test( 'the row of the place shown is marked: Projects and Chats are their selectors, a project its preview', () =>
{
    const current = ( state ) => workspaceTreeRows( state, defaultOpen() ).filter( ( row ) => row.current ).map( ( row ) => row.key );

    assert.deepEqual( current( workspace( { place: 'projects' } ) ), [ 'projects' ] );
    assert.deepEqual( current( workspace( { place: 'chats' } ) ), [ 'chats' ] );
    assert.deepEqual( current( workspace( { place: 'preview', previewId: 'p-app' } ) ), [ 'project:p-app' ] );
} );

test( 'a project previewed has its holders, nearest first, which the tree opens to show it', () =>
{
    assert.deepEqual( holdersOf( workspace(), 'p-trail' ).map( ( project ) => project.id ), [ 'p-run', 'p-health' ] );
    assert.deepEqual( holdersOf( workspace(), 'p-app' ), [] );

    const looping = workspace( { projects: [ { id: 'a', name: 'A', within: 'b' }, { id: 'b', name: 'B', within: 'a' } ] } );

    assert.deepEqual( holdersOf( looping, 'a' ).map( ( project ) => project.id ), [ 'b' ], 'a loop ends, not spins' );
} );

test( 'a preview keeps the person in the Workspace, so the panel stays the Workspace Explorer', () =>
{
    const previewed = reduce( workspace(), { type: 'place.open', place: 'preview', project: 'p-run' } );

    assert.equal( previewed.place, 'preview' );
    assert.equal( previewedProject( previewed ).name, 'Running' );
    assert.equal( projectHere( previewed ), null );

    assert.equal( reduce( workspace(), { type: 'place.open', place: 'preview', project: 'p-gone' } ).place, 'workspace',
        'a project not stored is not previewed' );

    const opened = reduce( previewed, { type: 'place.open', place: 'project', project: 'p-run' } );

    assert.equal( projectHere( opened ), 'p-run', 'opening goes in, and the Project Explorer takes the panel' );
} );

// Todd's review, 2026-12-10: a chat opened from the Chats selector was marked on the Navigator's strip, and the
// Workspace Explorer was still shown beside it.
test( 'the panel is the Workspace Explorer only while the Navigator marks the Workspace', () =>
{
    const at = ( change ) => workspaceExplorerShown( workspace( change ) );

    assert.equal( at( { place: 'workspace' } ), true );
    assert.equal( at( { place: 'chats' } ), true, 'the Chats selector is the Workspace\'s' );
    assert.equal( at( { place: 'preview', previewId: 'p-app' } ), true, 'a project previewed is still in the Workspace' );
    assert.equal( at( { place: 'chat', conversationId: 'c-2' } ), false, 'a chat in no project opened is marked on the strip instead' );
    assert.equal( at( { place: 'chat', conversationId: null, opening: 'c-2' } ), false, 'and so while it is still being opened' );
    assert.equal( at( { place: 'project', projectId: 'p-run' } ), false, 'in a project the panel is its Project Explorer' );
    assert.equal( at( { place: 'chat', conversationId: 'c-3' } ), false, 'and in a session of one' );
} );

test( 'a project deleted while previewed sends the pane to the projects selector', () =>
{
    const previewed = reduce( workspace(), { type: 'place.open', place: 'preview', project: 'p-app' } );
    const listed = reduce( previewed, { type: 'projects.list', items: workspace().projects.filter( ( project ) => project.id !== 'p-app' ) } );

    assert.equal( listed.place, 'projects' );
    assert.equal( listed.previewId, null );
} );

test( 'the levels opened are kept, and anything unreadable opens on the defaults', () =>
{
    const stored = { getItem: () => JSON.stringify( [ 'workspace', 'project:p-health' ] ) };

    assert.deepEqual( Array.from( readOpen( stored ) ), [ 'workspace', 'project:p-health' ] );
    assert.deepEqual( Array.from( readOpen( { getItem: () => '{' } ) ), Array.from( defaultOpen() ) );
    assert.deepEqual( Array.from( readOpen( { getItem: () => { throw new Error( 'refused' ); } } ) ), Array.from( defaultOpen() ) );
} );
