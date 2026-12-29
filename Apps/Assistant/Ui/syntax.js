// Code coloured by its language, for a reply's code blocks and a file's lines, by highlight.js (vendor/highlight.js,
// NOTICE.md). What it is coloured with is the person's choice (code-style.js); this only marks what each piece is.

import highlighter from './vendor/highlight.js/highlight.min.js';
import cmake from './vendor/highlight.js/languages/cmake.min.js';
import powershell from './vendor/highlight.js/languages/powershell.min.js';

highlighter.registerLanguage( 'cmake', cmake );
highlighter.registerLanguage( 'powershell', powershell );

// A file's language by its extension; one not here is shown uncoloured, never guessed from its text.
const byExtension = {
    c: 'c', h: 'cpp', cpp: 'cpp', cc: 'cpp', cxx: 'cpp', hpp: 'cpp', hxx: 'cpp', ixx: 'cpp', cppm: 'cpp', mpp: 'cpp', inl: 'cpp',
    cu: 'cpp', cuh: 'cpp', cs: 'csharp', java: 'java', kt: 'kotlin', swift: 'swift', go: 'go', rs: 'rust', m: 'objectivec',
    py: 'python', pyi: 'python', rb: 'ruby', php: 'php', lua: 'lua', pl: 'perl', r: 'r',
    js: 'javascript', mjs: 'javascript', cjs: 'javascript', jsx: 'javascript', ts: 'typescript', tsx: 'typescript',
    json: 'json', jsonl: 'json', yml: 'yaml', yaml: 'yaml', toml: 'ini', ini: 'ini', cfg: 'ini', xml: 'xml', html: 'xml',
    htm: 'xml', svg: 'xml', css: 'css', scss: 'scss', less: 'less', md: 'markdown', markdown: 'markdown', sql: 'sql',
    sh: 'bash', bash: 'bash', zsh: 'bash', ps1: 'powershell', psm1: 'powershell', psd1: 'powershell', cmake: 'cmake',
    mk: 'makefile', diff: 'diff', patch: 'diff', graphql: 'graphql', vb: 'vbnet'
};

const byName = { 'cmakelists.txt': 'cmake', makefile: 'makefile', gnumakefile: 'makefile' };

/** The language a file is written in, by its name; null when it is not one that is coloured. */
export function languageOfPath( path )
{
    if ( typeof path !== 'string' )
        return null;

    const name = path.split( /[\\/]/ ).pop().toLowerCase();

    if ( byName[ name ] !== undefined )
        return byName[ name ];

    const dot = name.lastIndexOf( '.' );

    return dot > 0 ? byExtension[ name.slice( dot + 1 ) ] ?? null : null;
}

/** The language a code fence names, in any name highlight.js knows it by (c++, py, sh); null otherwise. */
export function languageOfFence( info )
{
    const word = typeof info === 'string' ? info.trim().split( /\s+/ )[ 0 ].toLowerCase() : '';

    return word.length > 0 && highlighter.getLanguage( word ) !== undefined ? word : null;
}

/** The language a pasted text seems to be in, or null when highlight.js is not sure of one. */
export function guessedLanguage( text )
{
    const guess = highlighter.highlightAuto( text.slice( 0, 20000 ) );

    return guess.relevance >= 5 && guess.language !== undefined ? guess.language : null;
}

/** The text as HTML, each piece in a span naming what it is; null for a language that is not coloured. */
export function colouredHtml( text, language )
{
    if ( language === null || highlighter.getLanguage( language ) === undefined )
        return null;

    try
    {
        return highlighter.highlight( text, { language, ignoreIllegals: true } ).value;
    } catch {
        return null;
    }
}

/**
 * The coloured HTML cut into its lines. A line closes the spans still open at its end and the next opens them again,
 * so a comment or string over several lines keeps its colour on each. A last newline ends the last line.
 */
export function colouredLines( text, language )
{
    const html = colouredHtml( text.replace( /\r\n/g, '\n' ), language );

    if ( html === null )
        return null;

    const lines = [];
    const open = [];
    let line = '';

    for ( const piece of html.split( /(<span[^>]*>|<\/span>|\n)/ ) )
    {
        if ( piece === '\n' )
        {
            lines.push( line + '</span>'.repeat( open.length ) );
            line = open.join( '' );
        }
        else
        {
            if ( piece.startsWith( '<span' ) )
                open.push( piece );
            else if ( piece === '</span>' )
                open.pop();

            line += piece;
        }
    }

    lines.push( line + '</span>'.repeat( open.length ) );

    if ( lines.length > 1 && lines[ lines.length - 1 ] === '' )
        lines.pop();

    return lines;
}
