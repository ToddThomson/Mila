// A project's app written by hand (AssistantProjectApps.md 12, steps 1 to 3; pages, 4.7): what Mila would write for a
// Running project with the kit -- an Overview, the Runs, Training, and each run's own page -- reading the project's
// activity records through its data tools, as the gpx reader makes them. The mock's records are five weeks of runs and
// their routes.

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

/**
 * A made-up loop of about @p kilometres: out along a shore, round a headland and back inland, as a watch records it
 * every few seconds. Always the same for one length.
 */
export function seedRoute( kilometres )
{
    const points = [];
    const count = 180;
    const centre = { lat: 49.3, lon: -123.14 };
    const radius = kilometres / ( 2 * Math.PI ) / 111.32;

    for ( let index = 0; index <= count; index = index + 1 )
    {
        const turn = index / count * 2 * Math.PI;
        const stretch = 1 + 0.35 * Math.sin( 2 * turn ) + 0.08 * Math.sin( 7 * turn );
        const lat = centre.lat + radius * 0.8 * stretch * Math.sin( turn );
        const lon = centre.lon + radius * 1.3 * stretch * Math.cos( turn ) / Math.cos( centre.lat * Math.PI / 180 );

        points.push( [ Math.round( lat * 1e6 ) / 1e6, Math.round( lon * 1e6 ) / 1e6 ] );
    }

    return points;
}

/**
 * The mock's activity records for the seeded runs, as the session's data tools list them and as the gpx reader writes
 * them: a summary of each run, and its points as content.
 */
export function runningRecords( now )
{
    return seedRuns( now ).map( ( run, index ) =>
    {
        const start = Date.parse( run.date );
        const day = run.date.slice( 0, 10 );
        const points = seedRoute( run.kilometres );
        const step = run.minutes * 60000 / ( points.length - 1 );

        return {
            id: ( index + 1 ).toString( 16 ).padStart( 32, '0' ),
            original: 'Runs/' + day + '.gpx',
            kind: 'activity',
            title: run.kilometres >= 14 ? 'Long run' : 'Morning run',
            when: { start: run.date, end: new Date( start + run.minutes * 60000 ).toISOString() },
            summary: { type: 'running', kilometres: run.kilometres, minutes: run.minutes, climb_metres: 0, heart_average: run.heart,
                heart_most: run.heart + 12, points: points.length, tracks: 1, creator: 'Mock watch' },
            from_outside: false,
            content: {
                fields: [ 'latitude', 'longitude', 'metres_up', 'time_ms', 'heart', 'cadence' ],
                tracks: [ { name: 'Run', type: 'running', points: points.map( ( [ lat, lon ], at ) => [ lat, lon, null, Math.round( start + at * step ), run.heart, null ] ) } ]
            }
        };
    } );
}

/** What the app's app.json names: the data tools it reads with. */
export const runningTools = [ 'list_records', 'read_record' ];

const script = String.raw`
kit.start( { name: 'Running', version: '4' }, async ( root ) =>
{
    // Its runs are the project's activity records, oldest first; a run's route is read when its page opens.
    const listed = await kit.call( 'list_records', { kind: 'activity', limit: 1000 } );
    const runs = listed.records
        .filter( ( record ) => record.when !== null && record.summary.kilometres > 0 && record.summary.minutes > 0 )
        .map( ( record ) => ( { id: record.id, date: record.when.start, kilometres: record.summary.kilometres, minutes: record.summary.minutes,
            heart: record.summary.heart_average } ) )
        .reverse();

    if ( runs.length === 0 )
    {
        root.append( kit.note( 'There are no runs in this project yet. Put your watch\'s activity files in its folder.' ) );

        return;
    }

    const day = 24 * 60 * 60 * 1000;
    const weekStart = ( date ) =>
    {
        const start = new Date( date );

        start.setHours( 0, 0, 0, 0 );

        return start.getTime() - ( ( start.getDay() + 6 ) % 7 ) * day;
    };
    const thisWeek = weekStart( Date.now() );
    const weeks = [];

    for ( let back = 4; back >= 0; back = back - 1 )
    {
        const start = thisWeek - back * 7 * day;
        const inWeek = runs.filter( ( run ) => weekStart( run.date ) === start );

        weeks.push( { start, runs: inWeek, kilometres: inWeek.reduce( ( sum, run ) => sum + run.kilometres, 0 ) } );
    }

    const current = weeks[ weeks.length - 1 ];
    const previous = weeks[ weeks.length - 2 ];
    const longest = runs.reduce( ( best, run ) => run.kilometres > best.kilometres ? run : best, runs[ 0 ] );
    const pace = ( run ) => run.minutes / run.kilometres;
    const runOn = ( date ) => runs.find( ( run ) => run.date === date ) ?? null;
    const isLong = ( run ) => run.kilometres >= 14;
    const when = ( run ) => kit.format.date( run.date, 'weekday' );

    kit.pages( root, [
        {
            id: 'overview',
            name: 'Overview',
            about: () => 'Running is showing its Overview: ' + current.kilometres.toFixed( 1 ) + ' km this week, ' + runs.length + ' runs in five weeks.',
            draw: ( page ) => page.append(
                kit.figures( [
                    { label: 'This week', value: current.kilometres, unit: 'km', digits: 1, change: current.kilometres - previous.kilometres, against: 'on last week' },
                    { label: 'Runs in five weeks', value: runs.length },
                    { label: 'Longest run', value: longest.kilometres, unit: 'km', digits: 1 }
                ] ),
                kit.row(
                    kit.section( 'Distance by week', kit.chart( { kind: 'bars', unit: 'km', digits: 0, highlight: 'last',
                        series: [ { name: 'Distance', points: weeks.map( ( week ) => ( { at: week.start, value: week.kilometres } ) ) } ] } ) ),
                    kit.section( 'Pace', kit.chart( { kind: 'line', format: 'clock', unit: '/km', highlight: 'last',
                        series: [ { name: 'Pace', points: runs.map( ( run ) => ( { at: run.date, value: pace( run ) } ) ) } ] } ),
                        kit.note( 'Lower is faster.' ) ) ) )
        },
        {
            id: 'runs',
            name: 'Runs',
            about: () => 'Running is showing its Runs page: a table of the ' + runs.length + ' runs, newest first.',
            draw: ( page ) => page.append( kit.section( 'Runs', kit.table( {
                columns: [
                    { key: 'date', label: 'Date', format: 'weekday' },
                    { key: 'kilometres', label: 'Distance', format: 'number', digits: 1, unit: 'km' },
                    { key: 'minutes', label: 'Time', format: 'duration' },
                    { key: 'pace', label: 'Pace', format: 'clock', unit: '/km' },
                    { key: 'heart', label: 'Heart rate', format: 'number', unit: 'bpm' }
                ],
                rows: [ ...runs ].reverse().map( ( run ) => ( { ...run, pace: pace( run ) } ) ),
                onRow: ( row ) => kit.open( 'run', { date: row.date } )
            } ), kit.note( 'Choose a run to see it on its own.' ) ) )
        },
        {
            id: 'training',
            name: 'Training',
            about: () => 'Running is showing its Training page: the longest run of each week, and the pace of long runs against the rest.',
            draw: ( page ) => page.append(
                kit.section( 'Longest run each week', kit.chart( { kind: 'bars', unit: 'km', digits: 1, highlight: 'last',
                    series: [ { name: 'Longest', points: weeks.map( ( week ) => ( { at: week.start,
                        value: week.runs.reduce( ( most, run ) => Math.max( most, run.kilometres ), 0 ) } ) ) } ] } ) ),
                kit.section( 'Pace of long runs and the rest', kit.chart( { kind: 'line', format: 'clock', unit: '/km', series: [
                    { name: 'Long', points: runs.filter( isLong ).map( ( run ) => ( { at: run.date, value: pace( run ) } ) ) },
                    { name: 'Others', points: runs.filter( ( run ) => !isLong( run ) ).map( ( run ) => ( { at: run.date, value: pace( run ) } ) ) } ] } ),
                    kit.note( 'Long runs are 14 km or more.' ) ) )
        },
        {
            id: 'run',
            name: 'Run',
            of: 'runs',
            about: ( params ) =>
            {
                const run = runOn( params.date );

                return run === null ? 'Running is showing a run that is no longer there.'
                    : 'Running is showing the run of ' + when( run ) + ': ' + run.kilometres.toFixed( 1 ) + ' km in ' + kit.format.duration( run.minutes )
                        + ', ' + kit.format.clock( pace( run ) ) + ' /km' + ( run.heart === null ? '.' : ', heart rate ' + run.heart + ' bpm.' );
            },
            draw: async ( page, params ) =>
            {
                const run = runOn( params.date );

                if ( run === null )
                {
                    page.append( kit.note( 'This run is no longer in the project.' ) );

                    return;
                }

                const read = await kit.call( 'read_record', { id: run.id } );
                const points = ( read.content?.tracks ?? [] ).flatMap( ( track ) => track.points.map( ( point ) => [ point[ 0 ], point[ 1 ] ] ) );
                const figures = [
                    { label: 'Distance', value: run.kilometres, unit: 'km', digits: 1 },
                    { label: 'Time', value: kit.format.duration( run.minutes ) },
                    { label: 'Pace', value: kit.format.clock( pace( run ) ), unit: '/km' }
                ];

                if ( run.heart !== null )
                    figures.push( { label: 'Heart rate', value: run.heart, unit: 'bpm' } );

                page.append( kit.section( 'Run of ' + when( run ), kit.figures( figures ) ) );

                if ( points.length > 1 )
                    page.append( kit.section( 'Route', kit.route( { points } ) ) );
            }
        }
    ] );
} );
`;

/** The app's document: the kit's parts over what the data tools give it, with no data of its own. */
export function runningApp()
{
    return '<!doctype html><html lang="en"><head><meta charset="utf-8"><title>Running</title></head><body>'
        + '<script>' + script + '</script></body></html>';
}
