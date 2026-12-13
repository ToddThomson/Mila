// Element construction for the views. Text goes in through textContent; the only HTML set from a
// string is markdown.js's escaped output and the fixed icons below.

export function element( tag, className, text )
{
    const created = document.createElement( tag );

    if ( className !== undefined && className !== null && className.length > 0 )
        created.className = className;

    if ( text !== undefined && text !== null )
        created.textContent = text;

    return created;
}

export function button( className, label, action )
{
    const created = element( 'button', className, label );
    created.type = 'button';

    if ( action !== undefined && action !== null )
        created.dataset.action = action;

    return created;
}

export function iconButton( className, icon, label, action )
{
    const created = button( className, null, action );
    created.innerHTML = icons[ icon ];
    created.setAttribute( 'aria-label', label );
    created.title = label;

    return created;
}

export function setIcon( target, icon )
{
    target.innerHTML = icons[ icon ];
}

/**
 * An attached image's thumbnail while the page still has the file, and the kind's icon otherwise:
 * a conversation opened from the store carries the name only.
 */
export function previewOrIcon( attachment, icon )
{
    if ( attachment.previewUrl === undefined || attachment.previewUrl === null )
        return icon;

    const thumbnail = element( 'img', 'attachment-thumbnail' );
    thumbnail.src = attachment.previewUrl;
    thumbnail.alt = '';

    return thumbnail;
}

export function clear( target )
{
    target.replaceChildren();
}

function svg( body )
{
    return '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">' + body + '</svg>';
}

export const icons = {
    plus: svg( '<line x1="12" y1="5" x2="12" y2="19"/><line x1="5" y1="12" x2="19" y2="12"/>' ),
    sidebar: svg( '<rect x="3" y="4" width="18" height="16" rx="2.5"/><line x1="9" y1="4" x2="9" y2="20"/>' ),
    play: svg( '<polygon points="7 5 19 12 7 19 7 5"/>' ),
    sidebarRight: svg( '<rect x="3" y="4" width="18" height="16" rx="2.5"/><line x1="15" y1="4" x2="15" y2="20"/>' ),
    chevronDown: svg( '<polyline points="6 9 12 15 18 9"/>' ),
    chevronUp: svg( '<polyline points="6 15 12 9 18 15"/>' ),
    chevronRight: svg( '<polyline points="9 6 15 12 9 18"/>' ),
    models: svg( '<rect x="4" y="4" width="16" height="6" rx="1.5"/><rect x="4" y="14" width="16" height="6" rx="1.5"/><line x1="8" y1="7" x2="8.01" y2="7"/><line x1="8" y1="17" x2="8.01" y2="17"/>' ),
    settings: svg( '<line x1="4" y1="7" x2="14" y2="7"/><line x1="18" y1="7" x2="20" y2="7"/><circle cx="16" cy="7" r="2"/><line x1="4" y1="17" x2="6" y2="17"/><line x1="10" y1="17" x2="20" y2="17"/><circle cx="8" cy="17" r="2"/>' ),
    more: svg( '<circle cx="5" cy="12" r="1"/><circle cx="12" cy="12" r="1"/><circle cx="19" cy="12" r="1"/>' ),
    attach: svg( '<path d="M21 11.5l-8.6 8.6a5 5 0 0 1-7.1-7.1l8.6-8.6a3.3 3.3 0 0 1 4.7 4.7l-8.6 8.6a1.7 1.7 0 0 1-2.4-2.4l7.9-7.9"/>' ),
    send: svg( '<line x1="12" y1="19" x2="12" y2="5"/><polyline points="6 11 12 5 18 11"/>' ),
    stop: '<svg viewBox="0 0 24 24" aria-hidden="true"><rect x="7" y="7" width="10" height="10" rx="1.5" fill="currentColor"/></svg>',
    copy: svg( '<rect x="9" y="9" width="12" height="12" rx="2"/><path d="M5 15H4a1 1 0 0 1-1-1V4a1 1 0 0 1 1-1h10a1 1 0 0 1 1 1v1"/>' ),
    check: svg( '<polyline points="20 6 9 17 4 12"/>' ),
    tool: svg( '<path d="M14.7 6.3a4 4 0 0 0-5.4 5.2L3.6 17.2a1.4 1.4 0 0 0 2 2l5.7-5.7a4 4 0 0 0 5.2-5.4l-2.5 2.5-2.1-.4-.4-2.1z"/>' ),
    close: svg( '<line x1="6" y1="6" x2="18" y2="18"/><line x1="18" y1="6" x2="6" y2="18"/>' ),
    image: svg( '<rect x="3" y="4" width="18" height="16" rx="2"/><circle cx="9" cy="10" r="1.75"/><polyline points="21 16 15.5 11 5 20"/>' ),
    audio: svg( '<path d="M9 18V6l10-2v12"/><circle cx="6.5" cy="18" r="2.5"/><circle cx="16.5" cy="16" r="2.5"/>' ),
    workspace: svg( '<rect x="4" y="4" width="6.5" height="6.5" rx="1.5"/><rect x="13.5" y="4" width="6.5" height="6.5" rx="1.5"/><rect x="4" y="13.5" width="6.5" height="6.5" rx="1.5"/><rect x="13.5" y="13.5" width="6.5" height="6.5" rx="1.5"/>' ),
    folder: svg( '<path d="M3.5 7.5a2 2 0 0 1 2-2h4l2 2h7a2 2 0 0 1 2 2v8a2 2 0 0 1-2 2h-13a2 2 0 0 1-2-2z"/>' ),
    folderOpen: svg( '<path d="M3.5 17.5v-10a2 2 0 0 1 2-2h4l2 2h6a2 2 0 0 1 2 2v1.5"/><path d="M3.5 17.5l2.6-6.2a1.5 1.5 0 0 1 1.4-.8h12.6a1 1 0 0 1 .9 1.4l-2.4 5.6a1.5 1.5 0 0 1-1.4 1h-12.2a1.5 1.5 0 0 1-1.5-1z"/>' ),
    document: svg( '<path d="M14 3.5H7.5a2 2 0 0 0-2 2v13a2 2 0 0 0 2 2h9a2 2 0 0 0 2-2V8z"/><path d="M14 3.5V8h4.5"/>' ),
    projects: svg('<rect x="3.5" y="6.5" width="17" height="12.5" rx="2"/><path d="M3.5 10.5h17M9 6.5V5a1 1 0 0 1 1-1h4a1 1 0 0 1 1 1v1.5"/>' ),
    chats: svg( '<path d="M20 12a7.5 7.5 0 0 1-11 6.6L4.5 20l1.3-4.2A7.5 7.5 0 1 1 20 12z"/>' ),
    activity: svg( '<path d="M3.5 12h4l2.5-6 4 12 2.5-6h4"/>' ),
    search: svg( '<circle cx="11" cy="11" r="6.5"/><path d="m20 20-4-4"/>' ),
    menu: svg( '<path d="M4 7h16M4 12h16M4 17h16"/>' ),
    chevronUpDown: svg( '<path d="m8 9 4-4 4 4M16 15l-4 4-4-4"/>' ),
    expand: svg( '<path d="M15 3h6v6M9 21H3v-6M21 3l-7 7M3 21l7-7"/>' ),
    tree: svg( '<path d="M5.5 4v12.5a1.5 1.5 0 0 0 1.5 1.5h4M5.5 9.5h5.5"/><rect x="12" y="6.5" width="7.5" height="6" rx="1.5"/><rect x="12" y="15" width="7.5" height="6" rx="1.5"/>' ),
    refresh: svg( '<path d="M20 11a8 8 0 0 0-14.5-4.5L4 8M4 4v4h4M4 13a8 8 0 0 0 14.5 4.5L20 16M20 20v-4h-4"/>' ),
    stepPending: svg( '<circle cx="12" cy="12" r="7" stroke-dasharray="2.75 2.75"/>' ),
    stepCurrent: svg( '<circle cx="12" cy="12" r="7" stroke-width="3.25"/>' ),
    stepDone: svg( '<circle cx="12" cy="12" r="7" fill="currentColor"/>' ),
    stepSkipped: svg( '<circle cx="12" cy="12" r="7"/><line x1="7.05" y1="16.95" x2="16.95" y2="7.05"/>' ),
    stepFailed: svg( '<circle cx="12" cy="12" r="7" stroke-width="2.5"/><path d="M9.5 9.5l5 5M14.5 9.5l-5 5"/>' )
};

const stepIcons = { pending: 'stepPending', in_progress: 'stepCurrent', done: 'stepDone', skipped: 'stepSkipped', failed: 'stepFailed' };

/**
 * A plan step's mark, one wherever a step is drawn (Todd, 2026-12-08): dashed not begun, a bold ring in progress,
 * filled once done, struck through when skipped, and crossed in the error colour when it failed (Todd, 2026-12-12: "Do
 * we not have a failure ring visual?"), so the marks read in order; Mila's spinner takes the bold ring's place while it
 * works in the step.
 */
export function stepMark( status, working )
{
    const mark = element( 'span', 'step-mark ' + status );

    if ( status === 'in_progress' && working )
        mark.append( element( 'span', 'caret' ) );
    else
        mark.innerHTML = icons[ stepIcons[ status ] ?? 'stepPending' ];

    mark.setAttribute( 'aria-hidden', 'true' );

    return mark;
}

/** Mila's mark, the page's own file. */
export function milaMark( className )
{
    const mark = element( 'img', className );
    mark.src = 'mila-mark.svg';
    mark.alt = '';

    return mark;
}
