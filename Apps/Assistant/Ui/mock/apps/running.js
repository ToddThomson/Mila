// A project's app written by hand (AssistantProjectApps.md 12, step 1): what Mila would write for a Running project,
// over five weeks of the mock's runs, held in the app itself until the project's data tools exist (step 3). It speaks
// MCP Apps itself, as an app Mila writes will until the kit does it for it (step 2).

const dayMilliseconds = 24 * 60 * 60 * 1000;

/** Five weeks of runs ending yesterday: a run most second days, the longest on Sundays. Always the same for one day. */
export function seedRuns( now )
{
    const runs = [];
    const today = new Date( now );

    today.setHours( 7, 0, 0, 0 );

    for ( let daysAgo = 35; daysAgo >= 1; daysAgo = daysAgo - 1 )
    {
        const day = new Date( today.getTime() - daysAgo * dayMilliseconds );
        const sunday = day.getDay() === 0;

        if ( !sunday && daysAgo % 2 === 1 )
            continue;

        // A gentle build: longer runs as the weeks go on, by a fixed pattern rather than chance.
        const build = ( 35 - daysAgo ) / 35;
        const kilometres = sunday ? 14 + 6 * build : 6 + ( daysAgo % 5 ) + 2 * build;
        const pace = sunday ? 6.1 - 0.2 * build : 5.6 - 0.25 * build + ( daysAgo % 3 ) * 0.1;
        const heart = Math.round( sunday ? 148 - 4 * build : 152 - 5 * build + ( daysAgo % 4 ) );

        runs.push( { date: day.toISOString(), kilometres: Math.round( kilometres * 10 ) / 10, minutes: Math.round( kilometres * pace * 10 ) / 10, heart } );
    }

    return runs;
}

const script = String.raw`
const runs = JSON.parse( document.getElementById( 'runs' ).textContent );
let nextId = 1;
const waiting = new Map();

function request( method, params )
{
    const id = nextId;

    nextId = nextId + 1;
    parent.postMessage( { jsonrpc: '2.0', id, method, params }, '*' );

    return new Promise( ( resolve ) => waiting.set( id, resolve ) );
}

function notify( method, params )
{
    parent.postMessage( { jsonrpc: '2.0', method, params }, '*' );
}

function applyContext( context )
{
    const variables = context?.styles?.variables ?? {};

    for ( const [ name, value ] of Object.entries( variables ) )
        document.documentElement.style.setProperty( name, value );

    if ( context?.theme )
        document.documentElement.dataset.theme = context.theme;
}

addEventListener( 'message', ( event ) =>
{
    const message = event.data;

    if ( event.source !== parent || message === null || typeof message !== 'object' || message.jsonrpc !== '2.0' )
        return;

    if ( message.method === undefined )
    {
        waiting.get( message.id )?.( message );
        waiting.delete( message.id );

        return;
    }

    if ( message.method === 'ui/notifications/host-context-changed' )
        applyContext( message.params );

    if ( message.method === 'ui/resource-teardown' )
        parent.postMessage( { jsonrpc: '2.0', id: message.id, result: {} }, '*' );
} );

const day = 24 * 60 * 60 * 1000;

function weekStart( date )
{
    const start = new Date( date );
    const back = ( start.getDay() + 6 ) % 7;

    start.setHours( 0, 0, 0, 0 );

    return start.getTime() - back * day;
}

function pace( run )
{
    const perKilometre = run.minutes / run.kilometres;
    const minutes = Math.floor( perKilometre );
    const seconds = Math.round( ( perKilometre - minutes ) * 60 );

    return minutes + ':' + String( seconds ).padStart( 2, '0' ) + ' /km';
}

function duration( minutes )
{
    const hours = Math.floor( minutes / 60 );
    const rest = Math.round( minutes - hours * 60 );

    return hours > 0 ? hours + ' h ' + rest + ' min' : rest + ' min';
}

function element( tag, className, text )
{
    const made = document.createElement( tag );

    if ( className )
        made.className = className;

    if ( text !== undefined )
        made.textContent = text;

    return made;
}

function figure( value, label, note )
{
    const box = element( 'div', 'figure' );

    box.append( element( 'div', 'figure-value', value ), element( 'div', 'figure-label', label ) );

    if ( note )
        box.append( element( 'div', 'figure-note', note ) );

    return box;
}

function draw()
{
    const now = Date.now();
    const thisWeek = weekStart( now );
    const weeks = [];

    for ( let back = 4; back >= 0; back = back - 1 )
    {
        const start = thisWeek - back * 7 * day;
        const inWeek = runs.filter( ( run ) => weekStart( run.date ) === start );

        weeks.push( { start, kilometres: inWeek.reduce( ( sum, run ) => sum + run.kilometres, 0 ), runs: inWeek.length } );
    }

    const current = weeks[ weeks.length - 1 ];
    const previous = weeks[ weeks.length - 2 ];
    const change = Math.round( current.kilometres - previous.kilometres );
    const longest = runs.reduce( ( best, run ) => run.kilometres > best.kilometres ? run : best, runs[ 0 ] );
    const root = document.getElementById( 'app' );

    root.replaceChildren();

    const figures = element( 'div', 'figures' );

    figures.append(
        figure( current.kilometres.toFixed( 1 ) + ' km', 'This week', ( change >= 0 ? '+' : '' ) + change + ' km on last week' ),
        figure( String( runs.length ), 'Runs in five weeks', '' ),
        figure( longest.kilometres.toFixed( 1 ) + ' km', 'Longest run', new Date( longest.date ).toLocaleDateString( undefined, { month: 'short', day: 'numeric' } ) ) );

    const chart = element( 'section', 'card' );
    const most = Math.max( ...weeks.map( ( week ) => week.kilometres ), 1 );
    const bars = element( 'div', 'bars' );

    for ( const week of weeks )
    {
        const column = element( 'div', 'bar-column' );
        const bar = element( 'div', week === current ? 'bar bar-current' : 'bar' );

        bar.style.height = Math.round( 100 * week.kilometres / most ) + '%';
        bar.title = week.kilometres.toFixed( 1 ) + ' km in ' + week.runs + ' runs';
        column.append( element( 'div', 'bar-value', week.kilometres.toFixed( 0 ) ), element( 'div', 'bar-track' ), element( 'div', 'bar-label',
            new Date( week.start ).toLocaleDateString( undefined, { month: 'short', day: 'numeric' } ) ) );
        column.querySelector( '.bar-track' ).append( bar );
        bars.append( column );
    }

    chart.append( element( 'h2', null, 'Distance by week' ), bars );

    const table = element( 'table' );
    const head = element( 'tr' );

    for ( const name of [ 'Date', 'Distance', 'Time', 'Pace', 'Heart rate' ] )
        head.append( element( 'th', null, name ) );

    table.append( head );

    for ( const run of [ ...runs ].reverse() )
    {
        const row = element( 'tr' );

        row.append( element( 'td', null, new Date( run.date ).toLocaleDateString( undefined, { weekday: 'short', month: 'short', day: 'numeric' } ) ),
            element( 'td', 'number', run.kilometres.toFixed( 1 ) + ' km' ), element( 'td', 'number', duration( run.minutes ) ),
            element( 'td', 'number', pace( run ) ), element( 'td', 'number', run.heart + ' bpm' ) );
        table.append( row );
    }

    const list = element( 'section', 'card' );

    list.append( element( 'h2', null, 'Runs' ), table );
    root.append( figures, chart, list );
}

const answer = await request( 'ui/initialize', { appInfo: { name: 'Running', version: '1' },
    appCapabilities: { availableDisplayModes: [ 'inline' ] }, protocolVersion: '2026-01-26' } );

applyContext( answer.result?.hostContext );
draw();
notify( 'ui/notifications/initialized', {} );
new ResizeObserver( () => notify( 'ui/notifications/size-changed',
    { width: document.documentElement.scrollWidth, height: document.documentElement.scrollHeight } ) ).observe( document.body );
`;

const style = `
:root { color-scheme: light dark; }
body { margin: 0; padding: 24px; font: 15px/1.5 var(--font-sans, system-ui, sans-serif); color: var(--color-text-primary, CanvasText);
  background: var(--color-background-secondary, Canvas); }
h2 { margin: 0 0 12px; font-size: 15px; font-weight: 600; }
.figures { display: grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr)); gap: 12px; margin-bottom: 16px; }
.figure, .card { background: var(--color-background-primary, Canvas); border: 1px solid var(--color-border-primary, GrayText);
  border-radius: 10px; padding: 14px 16px; }
.card { margin-bottom: 16px; }
.figure-value { font-size: 26px; font-weight: 680; letter-spacing: -.02em; }
.figure-label { color: var(--color-text-secondary, GrayText); font-size: 13px; }
.figure-note { color: var(--color-text-tertiary, GrayText); font-size: 12px; margin-top: 2px; }
.bars { display: flex; gap: 14px; align-items: stretch; height: 180px; }
.bar-column { flex: 1; display: flex; flex-direction: column; align-items: center; gap: 4px; }
.bar-track { flex: 1; width: 100%; display: flex; align-items: flex-end; }
.bar { width: 100%; border-radius: 6px 6px 2px 2px; background: var(--color-text-info, #0a40c2); opacity: .55; }
.bar-current { background: var(--color-ring-primary, #0d818c); opacity: 1; }
.bar-value { font-size: 12px; color: var(--color-text-secondary, GrayText); }
.bar-label { font-size: 12px; color: var(--color-text-tertiary, GrayText); }
table { width: 100%; border-collapse: collapse; font-size: 14px; }
th { text-align: left; font-weight: 600; color: var(--color-text-secondary, GrayText); font-size: 12px; padding: 6px 8px;
  border-bottom: 1px solid var(--color-border-primary, GrayText); }
td { padding: 6px 8px; border-bottom: 1px solid var(--color-border-primary, GrayText); }
td.number { font-variant-numeric: tabular-nums; }
tr:last-child td { border-bottom: 0; }
`;

/** The app's document, its runs written into it. */
export function runningApp( now )
{
    const runs = JSON.stringify( seedRuns( now ) ).replace( /</g, '\\u003c' );

    return '<!doctype html><html lang="en"><head><meta charset="utf-8"><title>Running</title><style>' + style + '</style>'
        + '<script type="application/json" id="runs">' + runs + '</script></head><body><main id="app"></main>'
        + '<script type="module">' + script + '</script></body></html>';
}
