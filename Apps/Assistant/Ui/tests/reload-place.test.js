// A reload of the page returns the person to the place they were on (Todd's review, 2026-12-10), and only while what
// that place names is still stored.

import { test } from 'node:test';
import assert from 'node:assert/strict';
import { placeToKeep, placeToRestore, keepPlace, takeKeptPlace } from '../reload-place.js';

const state = {
    projects: [ { id: 'p-creatures', name: 'Creatures' } ],
    conversations: [ { id: 'c-kyoto', title: 'Kyoto' } ]
};

test( 'the place kept names its project, its project previewed or its chat', () =>
{
    assert.deepEqual( placeToKeep( { place: 'project', projectId: 'p-creatures' } ), { place: 'project', id: 'p-creatures' } );
    assert.deepEqual( placeToKeep( { place: 'preview', previewId: 'p-creatures' } ), { place: 'preview', id: 'p-creatures' } );
    assert.deepEqual( placeToKeep( { place: 'chat', conversationId: 'c-kyoto', opening: null } ), { place: 'chat', id: 'c-kyoto' } );
    assert.deepEqual( placeToKeep( { place: 'chats' } ), { place: 'chats', id: null } );
} );

test( 'a reload goes back there while it is stored, and stays where it opened otherwise', () =>
{
    assert.deepEqual( placeToRestore( { place: 'project', id: 'p-creatures' }, state ), { place: 'project', id: 'p-creatures' } );
    assert.deepEqual( placeToRestore( { place: 'chat', id: 'c-kyoto' }, state ), { place: 'chat', id: 'c-kyoto' } );
    assert.deepEqual( placeToRestore( { place: 'activity', id: null }, state ), { place: 'activity', id: null } );
    assert.equal( placeToRestore( { place: 'project', id: 'p-deleted' }, state ), null );
    assert.equal( placeToRestore( { place: 'workspace', id: null }, state ), null, 'the Workspace is where it opens anyway' );
    assert.equal( placeToRestore( null, state ), null );
    assert.equal( placeToRestore( 'garbled', state ), null );
} );

test( 'what was kept is taken once, and a storage that refuses keeps nothing', () =>
{
    const kept = new Map();
    const storage = { setItem: ( key, value ) => kept.set( key, value ), getItem: ( key ) => kept.get( key ) ?? null, removeItem: ( key ) => kept.delete( key ) };

    keepPlace( storage, { place: 'project', projectId: 'p-creatures' } );
    assert.deepEqual( takeKeptPlace( storage ), { place: 'project', id: 'p-creatures' } );
    assert.equal( takeKeptPlace( storage ), null );

    const refusing = { setItem: () => { throw new Error( 'refused' ); }, getItem: () => { throw new Error( 'refused' ); }, removeItem: () => {} };

    keepPlace( refusing, { place: 'chats' } );
    assert.equal( takeKeptPlace( refusing ), null );
} );
