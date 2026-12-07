// Running a project's program in a terminal window of its own, on each platform (AssistantProjects.md 4.6).

import { test } from 'node:test';
import assert from 'node:assert/strict';
import { EventEmitter } from 'node:events';
import { terminalCommands, runFirst } from '../src/program-run.js';

test( 'on Windows the program runs in a console of its own that stays open, in the project folder', () =>
{
    const [ run ] = terminalCommands( 'win32', 'C:\\Users\\a\\Documents\\Mila\\Hello World App\\build\\hello.exe',
        'C:\\Users\\a\\Documents\\Mila\\Hello World App' );

    assert.equal( run.command, 'cmd.exe' );
    assert.deepEqual( run.args, [ '/k', '""C:\\Users\\a\\Documents\\Mila\\Hello World App\\build\\hello.exe""' ] );
    assert.equal( run.options.cwd, 'C:\\Users\\a\\Documents\\Mila\\Hello World App' );
    assert.equal( run.options.detached, true );
    assert.equal( run.options.windowsVerbatimArguments, true );
} );

test( 'on macOS a program runs in Terminal, and an application opens as itself', () =>
{
    assert.deepEqual( terminalCommands( 'darwin', '/Users/a/Mila/Hello/build/hello', '/Users/a/Mila/Hello' )[ 0 ].args,
        [ '-a', 'Terminal', '/Users/a/Mila/Hello/build/hello' ] );
    assert.deepEqual( terminalCommands( 'darwin', '/Users/a/Mila/Hello/build/Hello.app', '/Users/a/Mila/Hello' )[ 0 ].args,
        [ '/Users/a/Mila/Hello/build/Hello.app' ] );
} );

test( 'on Linux each common terminal is tried, the paths given as arguments and never written into the script', () =>
{
    const commands = terminalCommands( 'linux', '/home/a/Mila/Hello World/build/hello', '/home/a/Mila/Hello World' );

    assert.deepEqual( commands.map( ( each ) => each.command ), [ 'x-terminal-emulator', 'gnome-terminal', 'konsole', 'xfce4-terminal', 'xterm' ] );

    for ( const each of commands )
    {
        assert.deepEqual( each.args.slice( -2 ), [ '/home/a/Mila/Hello World', '/home/a/Mila/Hello World/build/hello' ] );
        assert.ok( !each.args.some( ( argument ) => argument.includes( 'Hello World' ) && argument.includes( '"$' ) ) );
    }
} );

test( 'the first terminal on this computer runs it, and none at all says so', async () =>
{
    const started = [];
    const start = ( command ) =>
    {
        const child = new EventEmitter();
        child.unref = () => {};
        started.push( command );
        queueMicrotask( () => child.emit( command === 'konsole' ? 'spawn' : 'error', new Error( 'ENOENT' ) ) );

        return child;
    };

    assert.equal( await runFirst( terminalCommands( 'linux', '/p/hello', '/p' ), start ), true );
    assert.deepEqual( started, [ 'x-terminal-emulator', 'gnome-terminal', 'konsole' ] );

    const none = ( command ) =>
    {
        const child = new EventEmitter();
        queueMicrotask( () => child.emit( 'error', new Error( 'ENOENT ' + command ) ) );

        return child;
    };

    assert.equal( await runFirst( terminalCommands( 'linux', '/p/hello', '/p' ), none ), false );
} );
