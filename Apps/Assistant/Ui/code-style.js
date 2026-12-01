// How code is coloured, the person's choice in Settings > Display and the window's own (Todd, 2026-11-30: "code syntax
// colouring and user preferences for styled output"): Mila's colours, or one of highlight.js's themes. Each comes in a
// light and a dark form, and the window's follows the system's, as the rest of the page does.

export const codeStyles = [
    { value: 'mila', label: 'Mila', light: null, dark: null },
    { value: 'github', label: 'GitHub', light: 'github', dark: 'github-dark' },
    { value: 'atom-one', label: 'Atom One', light: 'atom-one-light', dark: 'atom-one-dark' },
    { value: 'tokyo-night', label: 'Tokyo Night', light: 'tokyo-night-light', dark: 'tokyo-night-dark' },
    { value: 'solarized', label: 'Solarized', light: 'solarized-light', dark: 'solarized-dark' }
];

export const codeStyleKey = 'mila.display.code_style';

/** The style kept in this storage; Mila's when none is, or one no longer offered. */
export function readCodeStyle( storage )
{
    let kept = null;

    try
    {
        kept = storage?.getItem( codeStyleKey ) ?? null;
    } catch {
        kept = null;
    }

    return codeStyles.some( ( style ) => style.value === kept ) ? kept : 'mila';
}

export function keepCodeStyle( storage, value )
{
    try
    {
        storage?.setItem( codeStyleKey, value );
    } catch {
        // Not kept: the next window opens with Mila's colours.
    }
}

function themeLink( page, id, media )
{
    let link = page.getElementById( id );

    if ( link === null )
    {
        link = page.createElement( 'link' );
        link.id = id;
        link.rel = 'stylesheet';
        link.media = media;
        page.head.append( link );
    }

    return link;
}

/**
 * Colours the page's code in this style: the root says which, for Mila's own colours in styles.css, and a theme's light
 * and dark sheets are linked each for its scheme. After styles.css, so a theme's background is the code's.
 */
export function applyCodeStyle( page, value )
{
    const style = codeStyles.find( ( candidate ) => candidate.value === value ) ?? codeStyles[ 0 ];

    page.documentElement.dataset.codeStyle = style.value;

    for ( const scheme of [ 'light', 'dark' ] )
    {
        const id = 'code-style-' + scheme;

        if ( style[ scheme ] === null )
        {
            page.getElementById( id )?.remove();

            continue;
        }

        const link = themeLink( page, id, '(prefers-color-scheme: ' + scheme + ')' );
        const href = 'vendor/highlight.js/styles/' + style[ scheme ] + '.min.css';

        if ( link.getAttribute( 'href' ) !== href )
            link.setAttribute( 'href', href );
    }
}
