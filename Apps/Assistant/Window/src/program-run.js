// Running a program of a project in a terminal window of its own (AssistantProjects.md 4.6), from the session's
// program.run, which names a program it has held inside the project's folder. The person sees what it prints and can
// type to it; the window waits on nothing it starts.

import { spawn } from 'node:child_process';

// Linux has no one terminal: the system's choice first, then the common desktops' own, each given the same script.
const linuxTerminals = [
    [ 'x-terminal-emulator', [ '-e' ] ],
    [ 'gnome-terminal', [ '--' ] ],
    [ 'konsole', [ '-e' ] ],
    [ 'xfce4-terminal', [ '-x' ] ],
    [ 'xterm', [ '-e' ] ]
];

// The program runs in its folder, and the window stays once it ends, so what it printed can be read; the paths are
// arguments, never part of the script, so no name needs quoting.
const linuxScript = 'cd "$1" && "$2"; echo; read -r -p "Press Enter to close" _';

/**
 * The commands that would run @p location, a program, in a terminal window on @p platform with @p folder as where it
 * runs, in the order to try them: `[{ command, args, options }]`.
 */
export function terminalCommands( platform, location, folder )
{
    if ( platform === 'win32' )
    {
        // A console of its own (detached), kept open after the program ends (/k). The doubled quotes are cmd's own rule
        // for a quoted path after /k, which spaces in the folder's name need.
        return [ { command: 'cmd.exe', args: [ '/k', '""' + location + '""' ],
            options: { cwd: folder, detached: true, stdio: 'ignore', windowsVerbatimArguments: true } } ];
    }

    if ( platform === 'darwin' )
    {
        // An application bundle opens as the application; any other program in Terminal, which keeps its window.
        const args = location.toLowerCase().endsWith( '.app' ) ? [ location ] : [ '-a', 'Terminal', location ];

        return [ { command: 'open', args, options: { cwd: folder, detached: true, stdio: 'ignore' } } ];
    }

    return linuxTerminals.map( ( [ command, before ] ) => ( { command,
        args: [ ...before, 'bash', '-c', linuxScript, 'bash', folder, location ],
        options: { cwd: folder, detached: true, stdio: 'ignore' } } ) );
}

/** Runs the first of @p commands that starts, each tried when the one before it is not on this computer. */
export function runFirst( commands, start = spawn )
{
    return new Promise( ( resolve ) =>
    {
        const next = ( index ) =>
        {
            if ( index >= commands.length )
            {
                resolve( false );

                return;
            }

            const { command, args, options } = commands[ index ];
            const child = start( command, args, options );

            child.once( 'error', () => next( index + 1 ) );
            child.once( 'spawn', () =>
            {
                child.unref();
                resolve( true );
            } );
        };

        next( 0 );
    } );
}
