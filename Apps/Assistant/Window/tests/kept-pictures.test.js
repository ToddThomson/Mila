// A pasted picture's file, and the chat pictures the page may be served.

import assert from 'node:assert/strict';
import { mkdtemp, readFile, readdir, rm, writeFile } from 'node:fs/promises';
import os from 'node:os';
import path from 'node:path';
import test from 'node:test';
import { chatPictureFile, createKeptPictures } from '../src/kept-pictures.js';

const hash = 'a'.repeat( 64 );

test( 'a pasted picture is kept until the session has answered for it', async () =>
{
    const folder = await mkdtemp( path.join( os.tmpdir(), 'mila-kept-' ) );
    const pictures = createKeptPictures( folder );
    const file = await pictures.keep( new Uint8Array( [ 1, 2, 3 ] ).buffer );
    const other = await pictures.keep( new Uint8Array( [ 4 ] ) );

    assert.equal( path.dirname( file ), folder );
    assert.deepEqual( [ ...await readFile( file ) ], [ 1, 2, 3 ] );

    pictures.sent( { type: 'attachment.add', attachment_id: 'a1', path: file } );
    pictures.sent( { type: 'attachment.add', attachment_id: 'a2', path: other } );
    await pictures.answered( { type: 'attachment.accepted', attachment_id: 'a1' } );
    assert.deepEqual( await readdir( folder ), [ path.basename( other ) ] );

    await pictures.answered( { type: 'attachment.refused', attachment_id: 'a2', reason: 'No' } );
    assert.deepEqual( await readdir( folder ), [] );
    await rm( folder, { recursive: true } );
} );

test( 'a file the page names itself is never deleted', async () =>
{
    const folder = await mkdtemp( path.join( os.tmpdir(), 'mila-kept-' ) );
    const own = path.join( folder, 'photo.jpg' );
    const pictures = createKeptPictures( path.join( folder, 'Pasted' ) );

    await writeFile( own, 'mine' );
    pictures.sent( { type: 'attachment.add', attachment_id: 'a1', path: own } );
    await pictures.answered( { type: 'attachment.accepted', attachment_id: 'a1' } );
    assert.equal( await readFile( own, 'utf8' ), 'mine' );
    await rm( folder, { recursive: true } );
} );

test( 'what is not bytes is not kept, and a start empties the folder', async () =>
{
    const folder = await mkdtemp( path.join( os.tmpdir(), 'mila-kept-' ) );
    const pictures = createKeptPictures( folder );

    assert.equal( await pictures.keep( 'C:/Windows/win.ini' ), null );
    assert.equal( await pictures.keep( null ), null );
    assert.equal( await pictures.keep( new ArrayBuffer( 0 ) ), null );

    await pictures.keep( new Uint8Array( [ 1 ] ) );
    await createKeptPictures( folder ).empty();
    assert.deepEqual( await readdir( folder ), [] );
    await rm( folder, { recursive: true } );
} );

test( 'only a chat\'s own pictures are served', () =>
{
    const chats = path.join( 'root', 'Chats' );
    const found = chatPictureFile( chats, '/chat-pictures/conversation-1/' + hash + '.png' );

    assert.equal( found.file, path.join( chats, 'conversation-1', hash + '.png' ) );
    assert.equal( found.contentType, 'image/png' );

    for ( const address of [ '/chat-pictures/../' + hash + '.png', '/chat-pictures/conversation-1/../' + hash + '.png', '/chat-pictures/conversation-1.json',
        '/chat-pictures/conversation-1/' + hash + '.heic', '/chat-pictures/conversation-1/' + hash + '.png/', '/chat-pictures/A/' + hash + '.png',
        '/chat-pictures/conversation-1/' + hash + '.png\n', '/index.html' ] )
        assert.equal( chatPictureFile( chats, address ), null, address );

    assert.equal( chatPictureFile( null, '/chat-pictures/conversation-1/' + hash + '.png' ), null );
} );
