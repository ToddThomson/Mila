// Code colouring (syntax.js, code-style.js): a file's language by its name, a fence's by any name highlight.js knows,
// model text still escaped once coloured, a file's lines each closing what they open, and the person's choice of
// colours kept, refused when unknown, and linked for each scheme.

import { test } from 'node:test';
import assert from 'node:assert/strict';

import { languageOfPath, languageOfFence, colouredHtml, colouredLines } from '../syntax.js';
import { codeStyles, codeStyleKey, readCodeStyle, keepCodeStyle, applyCodeStyle } from '../code-style.js';
import { renderMarkdown } from '../markdown.js';

test( 'a file is coloured by its name, and only by a name it has', () =>
{
    assert.equal( languageOfPath( 'C:\\Users\\Todd\\Hello World\\greeting.cpp' ), 'cpp' );
    assert.equal( languageOfPath( 'src/Agent.ixx' ), 'cpp' );
    assert.equal( languageOfPath( 'CMakeLists.txt' ), 'cmake' );
    assert.equal( languageOfPath( 'build/run.ps1' ), 'powershell' );
    assert.equal( languageOfPath( 'tool.py' ), 'python' );
    assert.equal( languageOfPath( 'app.mjs' ), 'javascript' );
    assert.equal( languageOfPath( 'notes.txt' ), null );
    assert.equal( languageOfPath( '.gitignore' ), null );
    assert.equal( languageOfPath( null ), null );
} );

test( 'a fence names its language as people write it', () =>
{
    assert.equal( languageOfFence( 'c++' ), 'c++' );
    assert.equal( languageOfFence( 'py' ), 'py' );
    assert.equal( languageOfFence( 'CMake' ), 'cmake' );
    assert.equal( languageOfFence( 'powershell' ), 'powershell' );
    assert.equal( languageOfFence( 'klingon' ), null );
    assert.equal( languageOfFence( '' ), null );
} );

test( 'coloured code is still escaped text', () =>
{
    const html = colouredHtml( 'auto page = "<script>alert(1)</script>";', 'cpp' );

    assert.ok( html.includes( 'hljs-string' ), html );
    assert.ok( html.includes( '&lt;script&gt;' ), html );
    assert.ok( !html.includes( '<script>' ), html );
    assert.equal( colouredHtml( 'plain', null ), null );
    assert.equal( colouredHtml( 'plain', 'no-such-language' ), null );
} );

test( 'a comment over several lines is coloured on each, and every line closes what it opens', () =>
{
    const lines = colouredLines( '/* first\r\n   second */\r\nint main() {}\r\n', 'cpp' );

    assert.equal( lines.length, 3, 'a last newline ends the last line' );
    assert.ok( lines[ 0 ].startsWith( '<span class="hljs-comment">' ), lines[ 0 ] );
    assert.ok( lines[ 1 ].startsWith( '<span class="hljs-comment">' ), lines[ 1 ] );

    for ( const line of lines )
        assert.equal( ( line.match( /<span/g ) ?? [] ).length, ( line.match( /<\/span>/g ) ?? [] ).length, line );

    assert.equal( colouredLines( 'a\nb', null ), null );
} );

test( 'a reply\'s code block in a known language is coloured, and one in no language is not', () =>
{
    const coloured = renderMarkdown( '```cpp\nexport module greeting;\n```' );
    const plain = renderMarkdown( '```\nexport module greeting;\n```' );

    assert.ok( coloured.includes( '<div class="code-block hljs">' ), coloured );
    assert.ok( coloured.includes( 'hljs-keyword' ), coloured );
    assert.ok( !plain.includes( 'hljs-keyword' ), plain );
    assert.ok( plain.includes( 'export module greeting;' ), plain );
} );

function memoryStorage()
{
    const kept = new Map();

    return { getItem: ( key ) => kept.get( key ) ?? null, setItem: ( key, value ) => kept.set( key, String( value ) ) };
}

test( 'the choice of colours is kept, and one not offered is Mila\'s', () =>
{
    const storage = memoryStorage();

    assert.equal( readCodeStyle( storage ), 'mila' );
    keepCodeStyle( storage, 'tokyo-night' );
    assert.equal( readCodeStyle( storage ), 'tokyo-night' );
    storage.setItem( codeStyleKey, 'retired-theme' );
    assert.equal( readCodeStyle( storage ), 'mila' );
    assert.equal( readCodeStyle( null ), 'mila' );
    assert.equal( readCodeStyle( { getItem() { throw new Error( 'blocked' ); } } ), 'mila' );
} );

function fakePage()
{
    const links = new Map();
    const page = {
        documentElement: { dataset: {} },
        head: { append: ( link ) => links.set( link.id, link ) },
        getElementById: ( id ) => links.get( id ) ?? null,
        createElement: () =>
        {
            const attributes = new Map();

            return { getAttribute: ( name ) => attributes.get( name ) ?? null, setAttribute: ( name, value ) => attributes.set( name, value ),
                remove() { links.delete( this.id ); } };
        }
    };

    return { page, links };
}

test( 'a theme is linked in its light and dark forms, each for its scheme, and Mila\'s links none', () =>
{
    const { page, links } = fakePage();

    applyCodeStyle( page, 'github' );
    assert.equal( page.documentElement.dataset.codeStyle, 'github' );
    assert.equal( links.get( 'code-style-light' ).getAttribute( 'href' ), 'vendor/highlight.js/styles/github.min.css' );
    assert.equal( links.get( 'code-style-light' ).media, '(prefers-color-scheme: light)' );
    assert.equal( links.get( 'code-style-dark' ).getAttribute( 'href' ), 'vendor/highlight.js/styles/github-dark.min.css' );
    assert.equal( links.get( 'code-style-dark' ).media, '(prefers-color-scheme: dark)' );

    applyCodeStyle( page, 'mila' );
    assert.equal( page.documentElement.dataset.codeStyle, 'mila' );
    assert.equal( links.size, 0 );
} );

test( 'every theme offered is in the page', async () =>
{
    const { existsSync } = await import( 'node:fs' );

    for ( const style of codeStyles.filter( ( candidate ) => candidate.light !== null ) )
    {
        for ( const sheet of [ style.light, style.dark ] )
            assert.ok( existsSync( new URL( '../vendor/highlight.js/styles/' + sheet + '.min.css', import.meta.url ) ), sheet );
    }
} );
