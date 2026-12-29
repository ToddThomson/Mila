// Pictures the window holds for the page (Specifications/Agents/Messages.md 8.1, 8.4): one pasted without a file, kept in
// the window's own folder until the session has read it, and those of a chat, served from the chat's folder alone.

import { randomUUID } from 'node:crypto';
import { mkdir, readdir, rm, writeFile } from 'node:fs/promises';
import path from 'node:path';

// The session's own limit on a picture's file (Messages.md 4.1).
export const maximumPictureBytes = 256 * 1024 * 1024;

const pictureTypes = { '.png': 'image/png', '.jpg': 'image/jpeg', '.webp': 'image/webp' };
const pagePrefix = '/chat-pictures/';

/** The one file a page's address names in the chats' folder, with its content type; null for any other address. */
export function chatPictureFile( chatsFolder, pathname )
{
    if ( chatsFolder === null || !pathname.startsWith( pagePrefix ) )
        return null;

    const match = /^([a-z0-9-]{1,64})\/([0-9a-f]{64}(\.png|\.jpg|\.webp))$/.exec( pathname.slice( pagePrefix.length ) );

    return match === null ? null : { file: path.join( chatsFolder, match[ 1 ], match[ 2 ] ), contentType: pictureTypes[ match[ 3 ] ] };
}

/**
 * The folder of pasted pictures. The window names every file in it; the page gives bytes and is given a path.
 */
export function createKeptPictures( folder )
{
    // The attachment each kept file was sent to the session as, so the session's answer says which to delete.
    const kept = new Set();
    const sentAs = new Map();

    async function remove( file )
    {
        kept.delete( file );

        try
        {
            await rm( file, { force: true } );
        }
        catch
        {
            // Still held by another program; the next start empties the folder.
        }
    }

    /** Deletes what a window that ended badly left behind. */
    async function empty()
    {
        const left = await readdir( folder ).catch( () => [] );

        for ( const name of left )
            await remove( path.join( folder, name ) );
    }

    /** The kept file's path, or null for something that is not bytes, is empty or is over the limit. */
    async function keep( bytes )
    {
        const size = bytes instanceof ArrayBuffer || ArrayBuffer.isView( bytes ) ? bytes.byteLength : 0;

        if ( size === 0 || size > maximumPictureBytes )
            return null;

        const file = path.join( folder, randomUUID() );

        try
        {
            await mkdir( folder, { recursive: true } );
            await writeFile( file, ArrayBuffer.isView( bytes ) ? bytes : new Uint8Array( bytes ), { flag: 'wx' } );
        }
        catch
        {
            await remove( file );

            return null;
        }

        kept.add( file );

        return file;
    }

    /** Follows what the page sends the session. */
    function sent( message )
    {
        if ( message.type === 'attachment.add' && kept.has( message.path ) )
            sentAs.set( message.attachment_id, message.path );
    }

    /** Follows what the session answers: accepted or refused, it is done with the file. */
    async function answered( message )
    {
        if ( message === null || typeof message !== 'object' || ( message.type !== 'attachment.accepted' && message.type !== 'attachment.refused' ) )
            return;

        const file = sentAs.get( message.attachment_id );

        if ( file === undefined )
            return;

        sentAs.delete( message.attachment_id );
        await remove( file );
    }

    return { empty, keep, sent, answered };
}
