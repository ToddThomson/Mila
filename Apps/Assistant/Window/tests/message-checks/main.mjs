// The checks of the message box in Electron itself (npm run test:messages): words typed by real keys, pastes and drops
// as the browser reports them, and what the page then sends the session (Specifications/Agents/Messages.md 5.2, 8.1,
// 8.2). The page runs its own mock session. Nothing is read from or written to the clipboard. Prints one line a check
// and exits 1 if any fails; --picture <file> also keeps a picture of the page.

import { app, BrowserWindow, session } from 'electron';
import { mkdtemp, mkdir, copyFile, writeFile } from 'node:fs/promises';
import os from 'node:os';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { registerPageSchemes, servePage, serveApps, pageUrl } from '../../src/page-protocol.js';
import { refuseNetwork } from '../../src/app-frame.js';

const here = path.dirname( fileURLToPath( import.meta.url ) );
const pageRoot = path.resolve( here, '..', '..', '..', 'Ui' );
const pictureAt = process.argv.indexOf( '--picture' );
const results = [];

function check( name, passed, detail = '' )
{
    results.push( passed );
    process.stdout.write( ( passed ? 'PASS ' : 'FAIL ' ) + name + ( passed || detail === '' ? '' : ' -- ' + detail ) + '\n' );
}

const wait = ( milliseconds ) => new Promise( ( resolve ) => setTimeout( resolve, milliseconds ) );

// What a check does to the page, as functions of its own the page is given once.
const helpers = `
window.fields = () => Array.from( document.querySelectorAll( '.composer-input' ) );
window.carry = ( data ) => { const transfer = new DataTransfer(); for ( const [ type, value ] of Object.entries( data ) ) type === 'file' ? transfer.items.add( value ) : transfer.setData( type, value ); return transfer; };
window.pasteInto = ( index, data ) =>
{
    const field = window.fields()[ index ];
    const event = new ClipboardEvent( 'paste', { clipboardData: window.carry( data ), bubbles: true, cancelable: true } );

    if ( !field.dispatchEvent( event ) )
        return 'taken';

    // What the browser does with a paste the page leaves to it.
    field.dispatchEvent( new InputEvent( 'beforeinput', { inputType: 'insertFromPaste', bubbles: true } ) );
    field.setRangeText( data[ 'text/plain' ], field.selectionStart, field.selectionEnd, 'end' );
    field.dispatchEvent( new InputEvent( 'input', { inputType: 'insertFromPaste', bubbles: true } ) );

    return 'left';
};
window.dropOn = ( data ) => window.fields()[ 0 ].dispatchEvent( new DragEvent( 'drop', { dataTransfer: window.carry( data ), bubbles: true, cancelable: true } ) );
true`;

registerPageSchemes();

app.whenReady().then( async () =>
{
    const chats = await mkdtemp( path.join( os.tmpdir(), 'mila-messages-' ) );
    const hash = 'b'.repeat( 64 );

    await mkdir( path.join( chats, 'conversation-1' ) );
    await copyFile( path.join( pageRoot, 'mock', 'harbour-at-dusk.png' ), path.join( chats, 'conversation-1', hash + '.png' ) );
    await writeFile( path.join( chats, 'conversation-1.json' ), '{}' );

    await refuseNetwork( session.defaultSession );
    servePage( pageRoot, () => chats );
    serveApps( pageRoot );

    const window = new BrowserWindow( { width: 1100, height: 900, show: false,
        webPreferences: { contextIsolation: true, nodeIntegration: false, sandbox: true, backgroundThrottling: false } } );
    const contents = window.webContents;
    const run = ( code ) => contents.executeJavaScript( code );
    const problems = [];

    contents.on( 'console-message', ( event ) => { if ( event.level === 'error' ) problems.push( event.message ); } );

    async function until( code )
    {
        for ( let tries = 0; tries < 100; tries = tries + 1 )
        {
            if ( await run( code ) )
                return true;

            await wait( 50 );
        }

        return false;
    }

    async function type( text )
    {
        for ( const letter of text )
        {
            contents.sendInputEvent( { type: 'char', keyCode: letter } );
            await wait( 5 );
        }

        await wait( 50 );
    }

    async function press( key, modifiers = [] )
    {
        contents.sendInputEvent( { type: 'keyDown', keyCode: key, modifiers } );

        if ( key === 'Enter' )
            contents.sendInputEvent( { type: 'char', keyCode: '\r', modifiers } );

        contents.sendInputEvent( { type: 'keyUp', keyCode: key, modifiers } );
        await wait( 60 );
    }

    // A hidden window gives the frame before last until one more is asked for.
    async function picture( name )
    {
        contents.invalidate();
        await contents.capturePage();
        await wait( 300 );
        await writeFile( process.argv[ pictureAt + 1 ] + name, ( await contents.capturePage() ).toPNG() );
    }

    const lastMessage = '[ ...document.querySelectorAll( ".turn.user" ) ].at( -1 )';

    await contents.loadURL( pageUrl + '?scenario=6' );
    check( 'the page opens with its message box', await until( '!!document.querySelector( ".composer-input:not(:disabled)" )' ) );
    await run( helpers );
    contents.focus();
    await run( 'window.fields()[ 0 ].focus()' );

    // Words, a short paste inside them, and typing after it.
    await type( 'Is this safe ' );
    check( 'a short paste is left to the field', await run( 'window.pasteInto( 0, { "text/plain": "rm -rf" } )' ) === 'left' );
    await type( ' ok' );
    check( 'only the pasted words are tinted', await run( '[ ...document.querySelectorAll( ".composer-mirror .pasted-words" ) ].map( ( e ) => e.textContent ).join( "|" )' ) === 'rm -rf' );
    check( 'the tint stands where its words do', await run( `( () => { const f = document.querySelector( '.composer-field' ); const m = f.querySelector( '.composer-mirror' ), a = f.querySelector( 'textarea' );
        const s = getComputedStyle( m ), t = getComputedStyle( a ); return s.font === t.font && s.lineHeight === t.lineHeight && s.letterSpacing === t.letterSpacing && m.clientWidth === a.clientWidth && s.paddingTop === t.paddingTop && s.paddingLeft === t.paddingLeft; } )()` ),
        await run( `JSON.stringify( [ '.composer-mirror', '.composer-field textarea' ].map( ( n ) => { const e = document.querySelector( n ), s = getComputedStyle( e ); return [ s.font, s.lineHeight, s.letterSpacing, e.clientWidth, s.padding ]; } ) )` ) );

    // A long paste of code in the middle.
    const code = 'def add(a, b):\n    return a\u200b + b\n';

    check( 'a long paste is taken as a block', await run( 'window.pasteInto( 0, { "text/plain": ' + JSON.stringify( code ) + ', "text/html": "<b>never read</b>" } )' ) === 'taken' );
    check( 'it stands between two fields', await run( 'window.fields().length' ) === 3 && await run( 'window.fields()[ 1 ].value' ) === code );
    check( 'it is called code and says what it hides', await run( 'document.querySelector( ".composer-field.code .hidden-line" ).textContent' ) === '1 hidden character' );
    check( 'the caret goes on after it', await run( 'document.activeElement === window.fields()[ 2 ]' ) );
    await type( 'Thanks' );

    if ( pictureAt > 0 )
        await picture( '-box.png' );

    await press( 'Enter' );

    check( 'the message is sent and the box is empty', await until( lastMessage + ' !== undefined' ) && await run( 'window.fields().length === 1 && window.fields()[ 0 ].value === ""' ) );
    check( 'the conversation shows the short paste tinted', await run( lastMessage + '.querySelector( ".pasted-words" ).textContent' ) === 'rm -rf' );
    check( 'and the code as a block with its label', await run( lastMessage + '.querySelector( "pre.pasted-code .hidden-character" ).textContent' ) === 'zero-width space' );
    check( 'and the typed words as they were', ( await run( lastMessage + '.querySelector( ".user-bubble" ).textContent' ) ).startsWith( 'Is this safe rm -rf ok' ) );
    check( 'nothing pasted became HTML', await run( lastMessage + '.querySelector( "b" ) === null' ) );

    if ( pictureAt > 0 )
        await picture( '-sent.png' );

    await until( '!document.getElementById( "app" ).classList.contains( "busy" )' );

    // Own words copied and pasted back stay typed; the same field's undo brings the marks back.
    await run( 'window.fields()[ 0 ].focus()' );
    await type( 'hello' );
    await run( '( () => { const f = window.fields()[ 0 ]; f.select(); f.dispatchEvent( new ClipboardEvent( "copy", { bubbles: true } ) ); f.setSelectionRange( 5, 5 ); } )()' );
    await run( 'window.pasteInto( 0, { "text/plain": "hello" } )' );
    check( 'the person\'s own words pasted back stay typed', await run( 'document.querySelectorAll( ".composer-mirror .pasted-words" ).length' ) === 0 );
    await run( 'window.pasteInto( 0, { "text/plain": "hello!" } )' );
    check( 'other words do not', await run( 'document.querySelector( ".composer-mirror .pasted-words" ).textContent' ) === 'hello!' );

    // A block taken out joins the words around it.
    await run( 'window.pasteInto( 0, { "text/plain": "one\\ntwo" } )' );
    await run( 'document.querySelector( "[data-action=remove-paste]" ).click()' );
    check( 'a block taken out leaves the words around it', await run( 'window.fields().length === 1 && window.fields()[ 0 ].value' ) === 'hellohellohello!' );
    await run( '( () => { const f = window.fields()[ 0 ]; f.select(); } )()' );
    await press( 'Backspace' );

    // Pictures: a snip, a paste that has words with its picture, and an address dragged from a page.
    const file = 'new File( [ new Uint8Array( [ 137, 80, 78, 71 ] ) ], "image.png", { type: "image/png" } )';

    check( 'a paste with words and a picture is its words', await run( 'window.pasteInto( 0, { "text/plain": "cells", file: ' + file + ' } )' ) === 'left' && await run( 'document.querySelectorAll( ".attachment-chip" ).length' ) === 0 );
    check( 'a picture alone is attached', await run( 'window.pasteInto( 0, { file: ' + file + ' } )' ) === 'taken' && await until( 'document.querySelector( ".attachment-chip:not(.pending)" ) !== null' ) );
    check( 'a snip is called Picture', await run( 'document.querySelector( ".attachment-chip .attachment-name" ).textContent' ) === 'Picture' );
    await run( 'window.dropOn( { "text/uri-list": "https://a.test/cat.png", "text/plain": "https://a.test/cat.png", "text/html": "<img src=\\"https://a.test/cat.png\\">" } )' );
    check( 'an address alone is refused in words, and not put in the box', await until( 'document.querySelector( ".attachment-chip.refused" )?.textContent === "Copy the picture and paste it here."' )
        && !( await run( 'window.fields().map( ( f ) => f.value ).join( "" )' ) ).includes( 'a.test' ) );

    // A chat's kept picture, and nothing else of the chats' folder.
    check( 'a chat\'s picture is served', ( await run( 'fetch( "/chat-pictures/conversation-1/' + hash + '.png" ).then( ( r ) => r.status + " " + r.headers.get( "content-type" ) )' ) ) === '200 image/png' );
    check( 'the chat itself is not', ( await run( 'fetch( "/chat-pictures/conversation-1.json" ).then( ( r ) => r.status )' ) ) === 404 );

    check( 'the page reported no error', problems.filter( ( problem ) => !problem.includes( '404' ) ).length === 0, problems.join( ' | ' ) );

    const failed = results.filter( ( passed ) => !passed ).length;

    process.stdout.write( results.length + ' checks, ' + failed + ' failed\n' );
    app.exit( failed === 0 ? 0 : 1 );
} ).catch( ( error ) =>
{
    process.stdout.write( 'FAIL the checks stopped -- ' + error.stack + '\n' );
    app.exit( 1 );
} );
