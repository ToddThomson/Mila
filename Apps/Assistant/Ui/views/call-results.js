// What a call found or did, in the person's words: one plain line, and when it gave many things -- records, rows,
// tries -- those things a click deeper (Todd, 2026-12-13: "The details are not going to be important to 99.9% of the
// users ... let the user drill into the detail for multi item output"). The tool's name, its arguments and its raw
// result are the model's, never drawn.

const shortDate = new Intl.DateTimeFormat( 'en-US', { month: 'short', day: 'numeric', year: 'numeric', timeZone: 'UTC' } );

/**
 * A call's outcome as the person reads it: `line`, and `items` with the words that open them in `itemsLabel`.
 * @param earlier The failed tries folded into this one, oldest first: each becomes an item, with this call the last.
 */
export function resultView( block, earlier = [] )
{
    if ( earlier.length > 0 )
    {
        const tries = [ ...earlier, block ];

        return {
            line: outcome( block ).line,
            items: tries.map( ( one, index ) => 'Try ' + ( index + 1 ) + ': ' + triedLine( one ) ),
            itemsLabel: tries.length + ' tries'
        };
    }

    return outcome( block );
}

/** One try in a list of tries: its line, and for a version that would not draw, why, as the check said. */
function triedLine( block )
{
    const view = outcome( block );

    return view.items.length === 0 ? view.line : view.line + ' ' + view.items.join( ' ' );
}

function outcome( block )
{
    if ( block.choices !== null && block.choices !== undefined )
        return plain( 'Runs once you allow it.' );

    if ( block.notRun )
        return plain( 'Not run.' );

    if ( block.result === null || block.result === undefined )
        return plain( 'Working on it.' );

    if ( block.decision === 'deny' )
        return plain( 'You declined it.' );

    if ( block.isError )
        return failure( block );

    // A plan's calls answer the model alone ("do its work now"); the plan itself is what the person sees.
    if ( block.name === 'make_plan' || block.name === 'propose_plan' || block.name === 'update_step' )
        return plain( '' );

    let parsed = null;

    try
    {
        parsed = JSON.parse( block.result );
    }
    catch
    {
        parsed = null;
    }

    if ( parsed !== null && typeof parsed === 'object' )
        return fromData( parsed );

    return fromText( String( block.result ) );
}

function plain( line )
{
    return { line, items: [], itemsLabel: '' };
}

/** Text: a few lines read as they are; more, the first line and the rest a click deeper. */
function fromText( text )
{
    const lines = text.split( '\n' ).map( ( line ) => line.trim() ).filter( ( line ) => line.length > 0 );

    if ( lines.length <= 3 )
        return plain( lines.join( ' ' ) );

    return { line: lines[ 0 ], items: lines.slice( 1 ), itemsLabel: counted( lines.length - 1, 'more line' ) };
}

/** A data tool's answer: its records, its matches or a record's rows, counted, each a click deeper. */
function fromData( data )
{
    if ( Array.isArray( data.records ) )
        return listed( data.records, data.more, 'record' );

    if ( Array.isArray( data.matches ) )
        return listed( data.matches, data.more, 'match' );

    const content = data.content;

    if ( content !== null && typeof content === 'object' && Array.isArray( content.rows ) )
    {
        const columns = Array.isArray( content.columns ) ? content.columns.join( ', ' ) : '';
        const line = counted( content.rows.length, 'row' ) + ( columns === '' ? '' : ' of ' + columns );

        return { line, items: content.rows.map( rowText ), itemsLabel: 'Show the rows' };
    }

    if ( content !== null && typeof content === 'object' )
    {
        const list = Object.values( content ).find( Array.isArray );

        if ( list !== undefined )
            return { line: 'Read ' + counted( list.length, 'entry', 'entries' ), items: list.map( rowText ), itemsLabel: 'Show them' };
    }

    const entries = Object.entries( data ).filter( ( [ , value ] ) => value !== null && value !== '' );

    return { line: 'Done.', items: entries.map( ( [ name, value ] ) => name + ': ' + rowText( value ) ), itemsLabel: 'Show what it gave' };
}

function listed( list, more, noun )
{
    const extra = Number.isInteger( more ) && more > 0 ? ', and ' + more + ' more' : '';
    const line = list.length === 0 ? 'None found' : counted( list.length, noun, noun === 'match' ? 'matches' : undefined ) + extra;

    return { line, items: list.map( recordText ), itemsLabel: list.length === 0 ? '' : 'Show them' };
}

/** A record as a line: the file it came from, its kind, its size and the time it covers. */
export function recordText( record )
{
    if ( record === null || typeof record !== 'object' )
        return String( record );

    const parts = [ record.original ?? record.title ?? record.id ?? 'A record' ];

    if ( typeof record.kind === 'string' )
        parts.push( record.kind );

    const summary = record.summary;

    if ( summary !== null && typeof summary === 'object' && Number.isInteger( summary.rows ) )
        parts.push( counted( summary.rows, 'row' ) );

    const span = timeSpan( record.when );

    if ( span !== '' )
        parts.push( span );

    return parts.join( ' · ' );
}

function timeSpan( when )
{
    if ( when === null || typeof when !== 'object' )
        return '';

    const start = Date.parse( when.start ?? '' );
    const end = Date.parse( when.end ?? '' );

    if ( Number.isNaN( start ) )
        return '';

    if ( Number.isNaN( end ) || end === start )
        return shortDate.format( start );

    return shortDate.format( start ) + ' to ' + shortDate.format( end );
}

function rowText( row )
{
    if ( Array.isArray( row ) )
        return row.map( ( value ) => ( value === null ? '' : String( value ) ) ).join( ' · ' );

    if ( row !== null && typeof row === 'object' )
        return Object.values( row ).map( ( value ) => ( value !== null && typeof value === 'object' ? JSON.stringify( value ) : String( value ) ) ).join( ' · ' );

    return String( row );
}

function counted( count, noun, plural = noun + 's' )
{
    return count + ' ' + ( count === 1 ? noun : plural );
}

/**
 * A failure in the person's words: for the project's app, what became of the version in a sentence, and why a version
 * would not draw one click deeper; for anything else, the reason with the gate's prefix and the lines written for the
 * model alone taken off.
 */
function failure( block )
{
    const text = String( block.result ).replace( /^Error: tool '[^']*' failed: /, '' );

    if ( block.name === 'write_app' )
    {
        if ( /not checked or kept|versions of the app were refused/.test( text ) )
            return plain( 'Not tried: three versions had already been turned down.' );

        if ( /does not call kit\.start|loads .* from the web/.test( text ) )
            return plain( 'It was not written with the parts apps are made of.' );

        if ( /does not load as it should/.test( text ) )
        {
            const problems = text.split( '\n' ).map( ( line ) => line.trim() ).filter( ( line ) => line.startsWith( '- ' )
                && !line.startsWith( '- For reference, ' ) ).map( ( line ) => line.slice( 2 ) );

            return { line: 'It would not draw, so it was not kept.', items: problems, itemsLabel: 'Why' };
        }
    }

    return plain( failureText( text ) );
}

/**
 * What went wrong, for the person: the gate's "Error: tool 'x' failed:" prefix taken off, and the lines written for the
 * model alone -- what its data calls gave, what to do next -- left out (Todd, 2026-12-12: "KISS").
 */
export function failureText( result )
{
    const text = String( result ).replace( /^Error: tool '[^']*' failed: /, '' );
    const forModel = /^(- For reference, |The app is as it was\.|That is \d+ versions refused|Read the kit's description|Write it with the kit's parts)/;

    return text.split( '\n' ).filter( ( line ) => !forModel.test( line.trim() ) ).join( '\n' ).trim();
}
