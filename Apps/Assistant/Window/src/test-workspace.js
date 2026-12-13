// A test workspace for development: `--workspace <dir>` gives the session, the projects it makes and the window's own
// data a folder each under one root, so a run in development touches none of the person's own (MilaAssistant.md 6.2).
// A packaged build has no such flag.

import path from 'node:path';

/**
 * The root `--workspace <dir>` or `--workspace=<dir>` names, made absolute, or null when none is named or the build is
 * packaged.
 *
 * @param argv The window's arguments.
 * @param packaged app.isPackaged.
 * @param pathModule path.win32 or path.posix; the running platform's by default.
 */
export function testWorkspaceRoot( argv, packaged, pathModule = path )
{
    if ( packaged )
        return null;

    const name = '--workspace';

    for ( let index = 0; index < argv.length; index = index + 1 )
    {
        const value = argv[ index ];
        let given = null;

        if ( value.startsWith( name + '=' ) )
            given = value.slice( name.length + 1 );
        else if ( value === name && index + 1 < argv.length )
            given = argv[ index + 1 ];

        if ( given !== null && given.length > 0 )
            return pathModule.resolve( given );
    }

    return null;
}

/**
 * The three folders under a test workspace's root: the session's workspace, where it makes new projects, and the
 * window's own data.
 */
export function testWorkspaceFolders( root, pathModule = path )
{
    return {
        workspace: pathModule.join( root, 'Workspace' ),
        projects: pathModule.join( root, 'Projects' ),
        window: pathModule.join( root, 'Window' )
    };
}

/** The session's arguments for a test workspace's folders, or none for the person's own. */
export function sessionArguments( folders )
{
    if ( folders === null )
        return [];

    return [ '--workspace', folders.workspace, '--projects-folder', folders.projects ];
}
