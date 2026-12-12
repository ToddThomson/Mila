// An app's document with the kit written into it (AssistantProjectApps.md 4.3, 4.5): the app's frame loads nothing,
// so the kit's script and style go into the document itself, ahead of the app's own. No DOM here, so it is tested in
// Node; the view (views/project-app.js) loads the kit's files and composes.

/** The kit this page carries. An app names the version it was written for; one newer than this is not shown. */
export const kitVersion = 1;

export const kitFiles = { script: 'app-kit/kit.js', style: 'app-kit/kit.css' };

/** The kit's two files as text, read by @p readText (a path relative to the page to its text). */
export async function loadKit( readText )
{
    const [ script, style ] = await Promise.all( [ readText( kitFiles.script ), readText( kitFiles.style ) ] );

    return { script, style };
}

/** Whether an app written for kit @p wanted can be shown with this page's kit. */
export function kitServes( wanted )
{
    return Number.isSafeInteger( wanted ) && wanted >= 1 && wanted <= kitVersion;
}

/**
 * @p html with the kit's style and script first in its head, so the kit is there before any script of the app's runs.
 * Throws if the kit's own text would end the element it is put in.
 */
export function composeApp( html, kit )
{
    if ( /<\/script/i.test( kit.script ) || /<\/style/i.test( kit.style ) )
        throw new Error( 'The kit\'s text closes the element it is written into.' );

    const written = '<style data-kit="' + kitVersion + '">' + kit.style + '</style><script data-kit="' + kitVersion + '">' + kit.script + '</script>';
    const head = /<head(\s[^>]*)?>/i.exec( html );

    if ( head !== null )
        return html.slice( 0, head.index + head[ 0 ].length ) + written + html.slice( head.index + head[ 0 ].length );

    const opening = /<html(\s[^>]*)?>/i.exec( html );

    if ( opening !== null )
        return html.slice( 0, opening.index + opening[ 0 ].length ) + '<head>' + written + '</head>' + html.slice( opening.index + opening[ 0 ].length );

    const doctype = /^\s*<!doctype[^>]*>/i.exec( html );

    if ( doctype !== null )
        return doctype[ 0 ] + written + html.slice( doctype[ 0 ].length );

    return written + html;
}
