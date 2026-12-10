// A development run reloads the page when one of its files changes, so a change to the page shows in a second or two
// without a restart (Todd, 2026-12-10: "We need to speed up UI work"). A packaged window never watches. The page's
// tests and the mock session are not the page: the mock is a process of its own, started once.

import fs from 'node:fs';
import path from 'node:path';

const pageExtensions = new Set( [ '.js', '.css', '.html', '.svg', '.png' ] );
const notThePage = new Set( [ 'tests', 'mock', 'node_modules' ] );

/** Whether a file of the page's folder, by its path relative to it, is one the page loads. */
export function reloadsPage( relative )
{
    if ( typeof relative !== 'string' || relative.length === 0 )
        return false;

    const parts = relative.split( /[\\/]/ );

    return !notThePage.has( parts[ 0 ] ) && pageExtensions.has( path.extname( relative ).toLowerCase() );
}

/**
 * Watches @p pageRoot and calls @p reload once a change has settled for @p settleMilliseconds, so an editor's several
 * writes of one save reload the page once. Returns what stops the watching; a platform that cannot watch the folder
 * leaves the page to be reloaded by hand (Ctrl+R).
 */
export function watchPage( pageRoot, reload, settleMilliseconds = 150 )
{
    let timer = null;
    let watcher;

    try
    {
        watcher = fs.watch( pageRoot, { recursive: true }, ( event, file ) =>
        {
            if ( !reloadsPage( file === null ? '' : String( file ) ) )
                return;

            clearTimeout( timer );
            timer = setTimeout( reload, settleMilliseconds );
        } );
    } catch {
        return () => {};
    }

    watcher.on( 'error', () => {} );

    return () =>
    {
        clearTimeout( timer );
        watcher.close();
    };
}
