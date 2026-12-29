// Serves the page's own files at mila://app/, so the page has a real origin: its modules load,
// its 'self' means its own folder, and every message from it can be checked against that origin; and each project's
// app's proxy at mila-app://<project id>/ (app-frame.js), an origin of its own.

import { protocol } from 'electron';
import { readFile } from 'node:fs/promises';
import path from 'node:path';
import { chatPictureFile } from './kept-pictures.js';
import { appScheme, appFile, appFramePolicy } from './app-frame.js';

export const pageScheme = 'mila';
export const pageHost = 'app';
export const pageUrl = pageScheme + '://' + pageHost + '/index.html';

const contentTypes = {
    '.html': 'text/html; charset=utf-8',
    '.js': 'text/javascript; charset=utf-8',
    '.css': 'text/css; charset=utf-8',
    '.svg': 'image/svg+xml',
    '.png': 'image/png',
    '.json': 'application/json',

    // The kit's description for the model, which the page reads and gives the session (AssistantProjectApps.md 4.6).
    '.md': 'text/markdown; charset=utf-8'
};

/**
 * Called before the app is ready, as Electron requires, and once for both schemes: a standard, secure scheme resolves
 * relative URLs, has an origin per host and is a secure context. Only the page fetches.
 */
export function registerPageSchemes()
{
    const page = { scheme: pageScheme, privileges: { standard: true, secure: true, supportFetchAPI: true } };
    const apps = { scheme: appScheme, privileges: { standard: true, secure: true } };

    protocol.registerSchemesAsPrivileged( [ page, apps ] );
}

export function isPageUrl( text )
{
    try
    {
        const parsed = new URL( text );

        return parsed.protocol === pageScheme + ':' && parsed.host === pageHost;
    }
    catch
    {
        return false;
    }
}

function notFound()
{
    const options = { status: 404 };

    return new Response( 'Not found', options );
}

/**
 * Only files inside the page's folder are served, and the pictures of a chat; a path that climbs out is not found.
 *
 * @param chatsFolder Gives the folder of the session's chats, or null before the session has said it.
 */
export function servePage( pageRoot, chatsFolder = () => null )
{
    async function handle( request )
    {
        if ( !isPageUrl( request.url ) )
            return notFound();

        const parsed = new URL( request.url );
        const picture = chatPictureFile( chatsFolder(), parsed.pathname );

        if ( picture !== null )
        {
            const headers = { 'content-type': picture.contentType, 'x-content-type-options': 'nosniff' };

            return readFile( picture.file ).then( ( body ) => new Response( body, { headers } ), notFound );
        }

        const relative = decodeURIComponent( parsed.pathname );
        const file = path.resolve( pageRoot, '.' + relative );
        const inside = file.startsWith( pageRoot + path.sep );
        const extension = path.extname( file ).toLowerCase();
        const contentType = contentTypes[ extension ];

        if ( !inside || contentType === undefined )
            return notFound();

        try
        {
            const body = await readFile( file );
            const headers = { 'content-type': contentType };
            const options = { headers };

            return new Response( body, options );
        }
        catch
        {
            return notFound();
        }
    }

    protocol.handle( pageScheme, handle );
}

/**
 * The proxy's two files, from the page's `app-frame` folder, for any project: the project is the origin, not a folder.
 * The proxy's page carries the app's fixed policy (AssistantProjectApps.md 4.5).
 */
export function serveApps( pageRoot )
{
    const folder = path.join( pageRoot, 'app-frame' );

    async function handle( request )
    {
        const file = appFile( request.url );

        if ( file === null )
            return notFound();

        try
        {
            const body = await readFile( path.join( folder, file ) );
            const headers = { 'content-type': contentTypes[ path.extname( file ) ] };

            if ( file === 'proxy.html' )
                headers[ 'content-security-policy' ] = appFramePolicy;

            const options = { headers };

            return new Response( body, options );
        }
        catch
        {
            return notFound();
        }
    }

    protocol.handle( appScheme, handle );
}
