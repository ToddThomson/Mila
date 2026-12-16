// Mila's kit for a project's app (AssistantProjectApps.md 4.3): the parts an app Mila writes draws with, and MCP Apps'
// conversation with the window done for it. A classic script the page writes into the app's document before the app's
// own (app-kit/compose.js), since the app's frame can load nothing; it leaves one global, `kit`, and touches nothing
// until a part is called. Every wrong use throws a KitError naming the part, written for the model to read.

( function ()
{
    'use strict';

    const version = 1;
    const protocolVersion = '2026-01-26';
    const svgNamespace = 'http://www.w3.org/2000/svg';

    // The chart's own coordinates; the drawing scales to the width it is given.
    const chartWidth = 640;

    // More series than this cannot be told apart in the window's two colours (AssistantProjectApps.md 4.3).
    const mostSeries = 2;

    // Points beyond this many are drawn as a line alone: a marker on each would merge into the line.
    const mostMarkers = 24;

    // Metres in one degree of latitude, and of longitude at the equator: the route's projection.
    const metresPerDegree = 111320;

    const surroundings = { locale: undefined, timeZone: undefined, app: 'The app' };

    class KitError extends Error
    {
        constructor( part, text )
        {
            super( 'kit.' + part + ': ' + text );
            this.name = 'KitError';
        }
    }

    function need( part, condition, text )
    {
        if ( !condition )
            throw new KitError( part, text );
    }

    const isRecord = ( value ) => value !== null && typeof value === 'object' && !Array.isArray( value );
    const isText = ( value ) => typeof value === 'string' && value.length > 0;

    function element( tag, className, text )
    {
        const made = document.createElement( tag );

        if ( className )
            made.className = className;

        if ( text !== undefined && text !== null )
            made.textContent = String( text );

        return made;
    }

    function drawing( tag, attributes, text )
    {
        const made = document.createElementNS( svgNamespace, tag );

        for ( const [ name, value ] of Object.entries( attributes ?? {} ) )
            made.setAttribute( name, String( value ) );

        if ( text !== undefined )
            made.textContent = String( text );

        return made;
    }

    function appendAll( parent, part, children )
    {
        for ( const child of children )
        {
            if ( child === null || child === undefined || child === false )
                continue;

            need( part, typeof child === 'string' || typeof child === 'number' || ( typeof child === 'object' && 'nodeType' in child ),
                'a child is an element a part made, or text' );
            parent.append( typeof child === 'number' ? String( child ) : child );
        }

        return parent;
    }

    function toTime( part, value )
    {
        // A date with no time of day, "2026-09" or "2026-09-01", is that day where the person is: Date.parse takes it
        // for midnight UTC, which west of Greenwich shows as the day before (first run, 2026-12-12: September's total
        // drawn as "Aug 31").
        const day = typeof value === 'string' ? /^(\d{4})(?:-(\d{2})(?:-(\d{2}))?)?$/.exec( value ) : null;
        const time = day !== null ? new Date( Number( day[ 1 ] ), Number( day[ 2 ] ?? 1 ) - 1, Number( day[ 3 ] ?? 1 ) ).getTime()
            : typeof value?.getTime === 'function' ? value.getTime()
            : typeof value === 'number' ? value
            : typeof value === 'string' ? Date.parse( value ) : Number.NaN;

        need( part, Number.isFinite( time ), 'not a date: ' + JSON.stringify( value ) + '; give a Date, an ISO 8601 text or milliseconds'
            + ( part === 'chart' ? ' (for values by name, such as by category, use kit.bars)' : '' ) );

        return time;
    }

    // ---- Formatting, in the person's own locale and time zone, once the window has said what they are.

    const dateStyles = {
        day: { month: 'short', day: 'numeric' },
        weekday: { weekday: 'short', month: 'short', day: 'numeric' },
        month: { month: 'short', year: 'numeric' },
        long: { year: 'numeric', month: 'long', day: 'numeric' },
        time: { hour: 'numeric', minute: '2-digit' }
    };

    const format = {
        number( value, options = {} )
        {
            need( 'format.number', typeof value === 'number' && Number.isFinite( value ), 'not a number: ' + JSON.stringify( value ) );

            // A currency symbol is money: written before the amount, in cents (first run, 2026-12-12: "68.2 $").
            const money = typeof options.unit === 'string' && /^[A-Z]{0,2}[$€£¥]$/.test( options.unit );
            const digits = options.digits ?? ( money ? 2 : Number.isInteger( value ) ? 0 : 1 );
            const number = new Intl.NumberFormat( surroundings.locale, { minimumFractionDigits: digits, maximumFractionDigits: digits } );

            if ( money )
                return ( value < 0 ? '−' : '' ) + options.unit + number.format( Math.abs( value ) );

            const text = number.format( value );

            return options.unit ? text + ' ' + options.unit : text;
        },

        date( value, style = 'day' )
        {
            need( 'format.date', dateStyles[ style ] !== undefined, 'no date style "' + style + '"; use ' + Object.keys( dateStyles ).join( ', ' ) );

            return new Intl.DateTimeFormat( surroundings.locale, { ...dateStyles[ style ], timeZone: surroundings.timeZone } )
                .format( new Date( toTime( 'format.date', value ) ) );
        },

        duration( minutes )
        {
            need( 'format.duration', typeof minutes === 'number' && Number.isFinite( minutes ) && minutes >= 0, 'minutes that are not a number of minutes: ' + JSON.stringify( minutes ) );

            const hours = Math.floor( minutes / 60 );
            const rest = Math.round( minutes - hours * 60 );

            return hours > 0 ? hours + ' h ' + rest + ' min' : rest + ' min';
        },

        clock( minutes )
        {
            need( 'format.clock', typeof minutes === 'number' && Number.isFinite( minutes ) && minutes >= 0, 'minutes that are not a number of minutes: ' + JSON.stringify( minutes ) );

            const seconds = Math.round( minutes * 60 );
            const hours = Math.floor( seconds / 3600 );
            const wholeMinutes = Math.floor( ( seconds % 3600 ) / 60 );
            const pad = ( number ) => String( number ).padStart( 2, '0' );

            return hours > 0 ? hours + ':' + pad( wholeMinutes ) + ':' + pad( seconds % 60 ) : wholeMinutes + ':' + pad( seconds % 60 );
        }
    };

    const numericFormats = [ 'number', 'duration', 'clock' ];

    /** A value as a table cell or an axis label shows it: by @p spec's `format`, `digits` and `unit`. */
    function shown( part, value, spec, row )
    {
        const how = spec.format ?? 'text';

        if ( typeof how === 'function' )
            return String( how( value, row ) );

        if ( value === null || value === undefined || value === '' )
            return '';

        const unit = spec.unit ? ' ' + spec.unit : '';

        switch ( how )
        {
            case 'number':
                return format.number( value, { digits: spec.digits, unit: spec.unit } );
            case 'date':
            case 'weekday':
            case 'month':
            case 'long':
            case 'time':
                return format.date( value, how === 'date' ? 'day' : how );
            case 'duration':
                return format.duration( value );
            case 'clock':
                return format.clock( value ) + unit;
            case 'text':
                return String( value ) + unit;
            default:
                throw new KitError( part, 'no format "' + how + '"; use number, date, weekday, month, long, time, duration, clock, text or a function' );
        }
    }

    // ---- Layout.

    function section( title, ...children )
    {
        need( 'section', isText( title ), 'its first argument is the section\'s title' );

        const made = element( 'section', 'kit-section' );

        made.append( element( 'h2', 'kit-section-title', title ) );

        return appendAll( made, 'section', children );
    }

    function row( ...children )
    {
        return appendAll( element( 'div', 'kit-row' ), 'row', children );
    }

    function note( text )
    {
        need( 'note', isText( text ), 'a note is text' );

        return element( 'p', 'kit-note', text );
    }

    // ---- A figure: a number with its label and its change.

    function figure( options )
    {
        need( 'figure', isRecord( options ), 'give it { label, value }, with unit, digits, change, against and better if wanted' );

        const { label, value, unit, digits, change, against, better = 'up' } = options;

        need( 'figure', isText( label ), 'a figure needs a label' );
        need( 'figure', ( typeof value === 'number' && Number.isFinite( value ) ) || isText( value ), 'a figure\'s value is a number or text' );
        need( 'figure', [ 'up', 'down', 'neither' ].includes( better ), 'better is "up", "down" or "neither"' );

        const box = element( 'div', 'kit-figure' );
        const valueText = typeof value === 'number' ? format.number( value, { digits, unit } ) : value + ( unit ? ' ' + unit : '' );

        box.append( element( 'div', 'kit-figure-value', valueText ), element( 'div', 'kit-figure-label', label ) );

        if ( change !== undefined && change !== null )
        {
            need( 'figure', typeof change === 'number' && Number.isFinite( change ), 'a change is a number, the difference from what it is against' );

            const sign = change > 0 ? '+' : change < 0 ? '−' : '±';
            const judged = better === 'neither' || change === 0 ? 'same' : ( change > 0 ) === ( better === 'up' ) ? 'good' : 'bad';
            const text = sign + format.number( Math.abs( change ), { digits, unit } ) + ( against ? ' ' + against : '' );

            box.append( element( 'div', 'kit-figure-change kit-' + judged, text ) );
        }

        return box;
    }

    function figures( list )
    {
        need( 'figures', Array.isArray( list ) && list.length > 0, 'give it a list of figures\' { label, value }' );

        const made = element( 'div', 'kit-figures' );

        // A figure kit.figure already made is taken as it is: a model writes either form (first run, 2026-12-12).
        for ( const item of list )
            made.append( typeof item === 'object' && item !== null && 'nodeType' in item ? item : figure( item ) );

        return made;
    }

    // ---- A table.

    function table( options )
    {
        need( 'table', isRecord( options ), 'give it { columns, rows }' );

        const { columns, rows, empty = 'Nothing yet.', onRow } = options;

        need( 'table', Array.isArray( columns ) && columns.length > 0, 'columns is a list of { key, label }' );
        need( 'table', Array.isArray( rows ), 'rows is a list of records' );
        need( 'table', onRow === undefined || typeof onRow === 'function', 'onRow is a function given the row\'s record, often opening its page' );

        for ( const column of columns )
        {
            need( 'table', isRecord( column ) && isText( column.key ) && isText( column.label ), 'each column is { key, label }, with format, digits, unit and align if wanted' );
            need( 'table', column.align === undefined || [ 'start', 'end', 'left', 'right' ].includes( column.align ),
                'a column\'s align is "start" or "end"' );
        }

        if ( rows.length === 0 )
            return element( 'p', 'kit-empty', empty );

        const holder = element( 'div', 'kit-table-holder' );
        const made = element( 'table', 'kit-table' );
        const head = element( 'thead' );
        const headRow = element( 'tr' );
        const body = element( 'tbody' );
        // "left" and "right" are what a model reaches for (first run, 2026-12-12): read as start and end.
        const sides = { left: 'start', right: 'end' };
        const alignOf = ( column ) => sides[ column.align ] ?? column.align ?? ( numericFormats.includes( column.format ) ? 'end' : 'start' );

        for ( const column of columns )
            headRow.append( element( 'th', 'kit-' + alignOf( column ), column.label ) );

        head.append( headRow );

        for ( const record of rows )
        {
            need( 'table', isRecord( record ), 'a row is a record of the columns\' keys' );

            const line = element( 'tr', onRow === undefined ? null : 'kit-row-link' );

            for ( const column of columns )
                line.append( element( 'td', 'kit-' + alignOf( column ), shown( 'table', record[ column.key ], column, record ) ) );

            if ( onRow !== undefined )
            {
                // A row that opens something is reached by the keyboard too.
                line.setAttribute( 'tabindex', '0' );
                line.addEventListener( 'click', () => onRow( record ) );
                line.addEventListener( 'keydown', ( event ) =>
                {
                    if ( event.key !== 'Enter' && event.key !== ' ' )
                        return;

                    event.preventDefault();
                    onRow( record );
                } );
            }

            body.append( line );
        }

        made.append( head, body );
        holder.append( made );

        return holder;
    }

    // ---- A list.

    function list( options )
    {
        need( 'list', isRecord( options ), 'give it { items }' );

        const { items, empty = 'Nothing yet.' } = options;

        need( 'list', Array.isArray( items ), 'items is a list of { title, detail, meta }' );

        if ( items.length === 0 )
            return element( 'p', 'kit-empty', empty );

        const made = element( 'ul', 'kit-list' );

        for ( const item of items )
        {
            need( 'list', isRecord( item ) && isText( item.title ), 'each item has a title, and a detail and a meta if wanted' );

            const line = element( 'li', 'kit-list-item' );
            const words = element( 'div', 'kit-list-words' );

            words.append( element( 'div', 'kit-list-title', item.title ) );

            if ( item.detail !== undefined )
                words.append( element( 'div', 'kit-list-detail', item.detail ) );

            line.append( words );

            if ( item.meta !== undefined )
                line.append( element( 'div', 'kit-list-meta', item.meta ) );

            made.append( line );
        }

        return made;
    }

    // ---- Values by name: spending by category, time by project. A chart is over time, so it cannot draw these; in
    // Todd's first project-app run (2026-12-12) the model gave it categories for dates three times over.

    const mostBars = 50;

    function bars( options )
    {
        need( 'bars', isRecord( options ), 'give it { items: [ { label, value } ], unit, digits }' );

        const { items, unit, digits, empty = 'Nothing yet.' } = options;

        need( 'bars', Array.isArray( items ), 'items is a list of { label, value }' );
        need( 'bars', items.length <= mostBars, 'at most ' + mostBars + ' bars; join the smallest into one' );

        if ( items.length === 0 )
            return element( 'p', 'kit-empty', empty );

        for ( const item of items )
        {
            need( 'bars', isRecord( item ) && ( isText( item.label ) || Number.isFinite( item.label ) ),
                'each item is { label, value } with a label: ' + JSON.stringify( item ) );
            need( 'bars', typeof item.value === 'number' && Number.isFinite( item.value ) && item.value >= 0,
                'a value is a number of 0 or more: ' + JSON.stringify( item ) );
        }

        const most = Math.max( ...items.map( ( item ) => item.value ) );
        const made = element( 'div', 'kit-bars' );

        for ( const item of items )
        {
            const row = element( 'div', 'kit-bar-row' );
            const track = element( 'span', 'kit-bar-track' );
            const fill = element( 'span', 'kit-bar-fill' );

            fill.style.width = ( most === 0 ? 0 : item.value / most * 100 ) + '%';
            track.append( fill );
            row.append( element( 'span', 'kit-bar-label', String( item.label ) ), track,
                element( 'span', 'kit-bar-value', format.number( item.value, { digits, unit } ) ) );
            made.append( row );
        }

        return made;
    }

    // ---- A form: what it asks is given to the app, never sent anywhere. The app's frame has no forms (no
    // allow-forms), and Chromium then never fires a form's submit event, so the button and the Enter key are the kit's.

    const fieldTypes = [ 'text', 'number', 'date', 'choice' ];

    function form( options )
    {
        need( 'form', isRecord( options ), 'give it { fields, onSubmit }, and submit for the button\'s words' );

        const { fields, submit = 'Apply', onSubmit } = options;

        need( 'form', Array.isArray( fields ) && fields.length > 0, 'fields is a list of { name, label, type }' );
        need( 'form', typeof onSubmit === 'function', 'onSubmit is a function given the fields\' values by name' );

        const made = element( 'div', 'kit-form' );
        const inputs = [];

        made.setAttribute( 'role', 'form' );

        function given()
        {
            const values = {};

            for ( const { field, type, input } of inputs )
            {
                const text = input.value;

                values[ field.name ] = type === 'number' ? ( text === '' ? null : Number( text ) ) : text;
            }

            onSubmit( values );
        }

        for ( const field of fields )
        {
            need( 'form', isRecord( field ) && isText( field.name ) && isText( field.label ), 'each field is { name, label, type }' );

            const type = field.type ?? 'text';

            need( 'form', fieldTypes.includes( type ), 'a field\'s type is ' + fieldTypes.join( ', ' ) );

            const holder = element( 'label', 'kit-field' );
            let input;

            if ( type === 'choice' )
            {
                need( 'form', Array.isArray( field.choices ) && field.choices.length > 0, 'a choice field needs choices: texts, or { value, label }' );
                input = element( 'select', 'kit-input' );

                for ( const choice of field.choices )
                {
                    const option = element( 'option', null, isRecord( choice ) ? choice.label : choice );

                    option.value = String( isRecord( choice ) ? choice.value : choice );
                    input.append( option );
                }
            } else {
                input = element( 'input', 'kit-input' );
                input.type = type;

                for ( const limit of [ 'min', 'max', 'step', 'placeholder' ] )
                {
                    if ( field[ limit ] !== undefined )
                        input.setAttribute( limit, String( field[ limit ] ) );
                }
            }

            input.name = field.name;

            if ( field.value !== undefined )
                input.value = String( field.value );

            if ( type !== 'choice' )
            {
                input.addEventListener( 'keydown', ( event ) =>
                {
                    if ( event.key !== 'Enter' )
                        return;

                    event.preventDefault();
                    given();
                } );
            }

            holder.append( element( 'span', 'kit-field-label', field.label ), input );
            made.append( holder );
            inputs.push( { field, type, input } );
        }

        const button = element( 'button', 'kit-button', submit );

        button.type = 'button';
        button.addEventListener( 'click', given );
        made.append( button );

        return made;
    }

    // ---- A chart over time.

    /** Round steps over [low, high], about @p count of them: the axis a reader can do arithmetic with. */
    function niceTicks( low, high, count )
    {
        const span = high - low;
        const raw = span > 0 ? span / count : Math.abs( high ) > 0 ? Math.abs( high ) / count : 1;
        const power = Math.pow( 10, Math.floor( Math.log10( raw ) ) );
        const step = [ 1, 2, 2.5, 5, 10 ].map( ( factor ) => factor * power ).find( ( candidate ) => candidate >= raw );
        const first = Math.floor( low / step ) * step;
        let last = Math.ceil( high / step ) * step;

        if ( last === first )
            last = first + step;

        const ticks = [];

        for ( let value = first; value <= last + step / 2; value = value + step )
            ticks.push( Math.round( value / step ) * step );

        return ticks;
    }

    /** At most @p most indices spread evenly over @p length, the first and last among them. */
    function spread( length, most )
    {
        if ( length <= most )
            return [ ...Array( length ).keys() ];

        const chosen = new Set();

        for ( let index = 0; index < most; index = index + 1 )
            chosen.add( Math.round( index * ( length - 1 ) / ( most - 1 ) ) );

        return [ ...chosen ];
    }

    function readSeries( series, kind )
    {
        need( 'chart', Array.isArray( series ) && series.length > 0, 'series is a list of { name, points }, points being { at, value }' );
        need( 'chart', series.length <= mostSeries, 'at most ' + mostSeries + ' series can be told apart; draw another chart for the rest' );
        need( 'chart', kind !== 'bars' || series.length === 1, 'bars take one series; draw a line for two' );

        return series.map( ( one ) =>
        {
            need( 'chart', isRecord( one ) && isText( one.name ), 'each series has a name' );
            need( 'chart', Array.isArray( one.points ) && one.points.length > 0, 'series "' + one.name + '" has no points' );

            const points = one.points.map( ( point ) =>
            {
                need( 'chart', isRecord( point ), 'a point is { at, value }' );
                need( 'chart', typeof point.value === 'number' && Number.isFinite( point.value ), 'a point\'s value is a number: ' + JSON.stringify( point.value ) );

                return { at: toTime( 'chart', point.at ), value: point.value };
            } );

            points.sort( ( left, right ) => left.at - right.at );

            return { name: one.name, points };
        } );
    }

    function chart( options )
    {
        need( 'chart', isRecord( options ), 'give it { series }, with kind, unit, digits, format, from, height and highlight if wanted' );

        const { kind = 'line', height = 220, highlight, from } = options;

        need( 'chart', kind === 'line' || kind === 'bars', 'kind is "line" or "bars"' );
        need( 'chart', highlight === undefined || highlight === 'last', 'highlight is "last" or left out' );
        need( 'chart', from === undefined || from === 'zero' || from === 'data', 'from is "zero" or "data"' );
        need( 'chart', typeof height === 'number' && height >= 120 && height <= 600, 'height is between 120 and 600' );

        const series = readSeries( options.series, kind );
        const valueSpec = { format: options.format ?? 'number', digits: options.digits, unit: options.unit };
        const values = series.flatMap( ( one ) => one.points.map( ( point ) => point.value ) );
        const startsAtZero = from === 'zero' || ( from === undefined && kind === 'bars' );
        const ticks = niceTicks( startsAtZero ? Math.min( 0, ...values ) : Math.min( ...values ), Math.max( ...values ), 4 );
        const low = ticks[ 0 ];
        const high = ticks[ ticks.length - 1 ];
        const named = series.length > 1;
        const margin = { left: 52, right: named ? 84 : 16, top: 14, bottom: 30 };
        const plotHeight = height - margin.top - margin.bottom;
        const yOf = ( value ) => margin.top + plotHeight - ( value - low ) / ( high - low ) * plotHeight;
        const first = series[ 0 ].points;
        const firstTime = Math.min( ...series.map( ( one ) => one.points[ 0 ].at ) );
        const lastTime = Math.max( ...series.map( ( one ) => one.points[ one.points.length - 1 ].at ) );
        const span = lastTime - firstTime;
        const labelStyle = span < 2 * 24 * 60 * 60 * 1000 ? 'time' : span > 300 * 24 * 60 * 60 * 1000 ? 'month' : 'day';

        const holder = element( 'div', 'kit-chart' );
        const picture = drawing( 'svg', { role: 'img', class: 'kit-chart-drawing' } );
        const rule = drawing( 'line', { y1: margin.top, y2: height - margin.bottom, class: 'kit-rule', visibility: 'hidden' } );
        const geometry = { width: chartWidth, marks: [] };

        picture.setAttribute( 'aria-label', series.map( ( one ) => one.name ).join( ' and ' ) + ', ' + first.length + ' points from '
            + format.date( firstTime ) + ' to ' + format.date( lastTime ) );

        if ( named )
        {
            const legend = element( 'div', 'kit-legend' );

            series.forEach( ( one, index ) =>
            {
                const key = element( 'span', 'kit-legend-key' );

                key.append( element( 'span', 'kit-swatch kit-series-' + index ), one.name );
                legend.append( key );
            } );
            holder.append( legend );
        }

        /** The chart drawn @p width pixels wide, so its text keeps its size at any width. */
        function paint( width )
        {
            // Where each point sits along the time axis: by its date for a line, one band each for bars.
            const plotWidth = width - margin.left - margin.right;
            const band = plotWidth / first.length;
            const xOfTime = ( time ) => margin.left + ( span === 0 ? plotWidth / 2 : ( time - firstTime ) / span * plotWidth );
            const xOf = ( point, index ) => kind === 'bars' ? margin.left + band * ( index + 0.5 ) : xOfTime( point.at );
            const mostLabels = Math.max( 2, Math.min( kind === 'bars' ? 8 : 6, Math.floor( plotWidth / 80 ) ) );
            const marks = [];

            geometry.width = width;
            picture.setAttribute( 'viewBox', '0 0 ' + width + ' ' + height );
            picture.replaceChildren();

            for ( const tick of ticks )
            {
                const y = yOf( tick );

                picture.append( drawing( 'line', { x1: margin.left, x2: width - margin.right, y1: y, y2: y, class: tick === 0 ? 'kit-baseline' : 'kit-grid' } ) );
                // An axis's round ticks read with no cents: "$3,900", not "$3,900.00".
                const tickSpec = valueSpec.digits === undefined && Number.isInteger( tick ) ? { ...valueSpec, digits: 0 } : valueSpec;

                picture.append( drawing( 'text', { x: margin.left - 8, y: y + 4, 'text-anchor': 'end', class: 'kit-axis' }, shown( 'chart', tick, tickSpec ) ) );
            }

            for ( const index of spread( first.length, mostLabels ) )
            {
                const point = first[ index ];

                picture.append( drawing( 'text', { x: xOf( point, index ), y: height - 8, 'text-anchor': 'middle', class: 'kit-axis' }, format.date( point.at, labelStyle ) ) );
            }

            if ( kind === 'bars' )
                paintBars( xOf, band, marks );
            else
                paintLines( xOf, marks );

            geometry.marks = marks;
            picture.append( rule );
        }

        function paintBars( xOf, band, marks )
        {
            const barWidth = Math.min( 40, Math.max( 2, band - 2 ) * 0.7 );
            const base = yOf( Math.max( low, 0 ) );

            first.forEach( ( point, index ) =>
            {
                const top = yOf( point.value );
                const x = xOf( point, index ) - barWidth / 2;
                const tall = Math.abs( base - top );
                const radius = Math.min( 4, barWidth / 2, tall );
                const upward = point.value >= 0;
                const end = upward ? top : base + tall;
                const right = x + barWidth;
                const shape = upward
                    ? 'M' + x + ' ' + base + 'V' + ( end + radius ) + 'Q' + x + ' ' + end + ' ' + ( x + radius ) + ' ' + end + 'H' + ( right - radius ) + 'Q' + right + ' ' + end + ' ' + right + ' ' + ( end + radius ) + 'V' + base + 'Z'
                    : 'M' + x + ' ' + base + 'V' + ( end - radius ) + 'Q' + x + ' ' + end + ' ' + ( x + radius ) + ' ' + end + 'H' + ( right - radius ) + 'Q' + right + ' ' + end + ' ' + right + ' ' + ( end - radius ) + 'V' + base + 'Z';
                const emphasised = highlight === 'last' && index === first.length - 1;
                const bar = drawing( 'path', { d: shape, class: emphasised ? 'kit-bar kit-emphasis' : 'kit-bar' } );

                picture.append( bar );
                marks.push( { x: xOf( point, index ), mark: bar } );

                if ( emphasised )
                    picture.append( drawing( 'text', { x: xOf( point, index ), y: top - 6, 'text-anchor': 'middle', class: 'kit-value' }, shown( 'chart', point.value, valueSpec ) ) );
            } );
        }

        function paintLines( xOf, marks )
        {
            series.forEach( ( one, seriesIndex ) =>
            {
                const path = one.points.map( ( point, index ) => ( index === 0 ? 'M' : 'L' ) + xOf( point, index ).toFixed( 1 ) + ' ' + yOf( point.value ).toFixed( 1 ) ).join( '' );

                picture.append( drawing( 'path', { d: path, class: 'kit-line kit-series-' + seriesIndex } ) );

                const lastIndex = one.points.length - 1;

                one.points.forEach( ( point, index ) =>
                {
                    const emphasised = highlight === 'last' && index === lastIndex;

                    if ( one.points.length <= mostMarkers || emphasised )
                        picture.append( drawing( 'circle', { cx: xOf( point, index ), cy: yOf( point.value ), r: 4, class: 'kit-marker kit-series-' + seriesIndex + ( emphasised ? ' kit-emphasis' : '' ) } ) );

                    if ( emphasised && !named )
                        picture.append( drawing( 'text', { x: xOf( point, index ), y: yOf( point.value ) - 10, 'text-anchor': 'middle', class: 'kit-value' }, shown( 'chart', point.value, valueSpec ) ) );
                } );

                if ( named )
                {
                    const last = one.points[ lastIndex ];

                    picture.append( drawing( 'text', { x: xOf( last, lastIndex ) + 8, y: yOf( last.value ) + 4, class: 'kit-direct' }, one.name ) );
                }
            } );

            for ( const [ index, point ] of first.entries() )
                marks.push( { x: xOf( point, index ), mark: null } );
        }

        paint( chartWidth );
        holder.append( picture );
        followWidth( holder, paint );
        hoverOver( holder, picture, rule, series, geometry, kind, valueSpec );

        return holder;
    }

    /** A part drawn again at the width the page gives it, once it is on the page and whenever that width changes. */
    function followWidth( holder, paint )
    {
        if ( typeof ResizeObserver !== 'function' )
            return;

        let drawnAt = chartWidth;

        new ResizeObserver( ( entries ) =>
        {
            const width = Math.round( entries[ 0 ].contentRect.width );

            if ( width < 80 || width === drawnAt )
                return;

            drawnAt = width;
            paint( width );
        } ).observe( holder );
    }

    /** The reading under the pointer: a rule at the nearest point, and its date and values beside it. */
    function hoverOver( holder, picture, rule, series, geometry, kind, valueSpec )
    {
        const tip = element( 'div', 'kit-tip' );
        let shownMark = null;

        tip.hidden = true;
        holder.append( tip );

        function leave()
        {
            tip.hidden = true;
            rule.setAttribute( 'visibility', 'hidden' );
            shownMark?.removeAttribute( 'data-hover' );
            shownMark = null;
        }

        picture.addEventListener( 'pointerleave', leave );
        picture.addEventListener( 'pointermove', ( event ) =>
        {
            const box = picture.getBoundingClientRect();
            const x = ( event.clientX - box.left ) / box.width * geometry.width;
            const marks = geometry.marks;
            let nearest = 0;

            marks.forEach( ( mark, index ) =>
            {
                if ( Math.abs( mark.x - x ) < Math.abs( marks[ nearest ].x - x ) )
                    nearest = index;
            } );

            const at = series[ 0 ].points[ nearest ].at;

            tip.replaceChildren( element( 'div', 'kit-tip-date', format.date( at, 'weekday' ) ) );

            for ( const [ index, one ] of series.entries() )
            {
                const point = kind === 'bars' ? one.points[ nearest ] : one.points.reduce( ( best, candidate ) => Math.abs( candidate.at - at ) < Math.abs( best.at - at ) ? candidate : best );
                const line = element( 'div', 'kit-tip-line' );

                if ( series.length > 1 )
                    line.append( element( 'span', 'kit-swatch kit-series-' + index ), one.name + ' ' );

                line.append( element( 'strong', null, shown( 'chart', point.value, valueSpec ) ) );
                tip.append( line );
            }

            const markX = marks[ nearest ].x;

            rule.setAttribute( 'x1', String( markX ) );
            rule.setAttribute( 'x2', String( markX ) );
            rule.setAttribute( 'visibility', kind === 'bars' ? 'hidden' : 'visible' );
            shownMark?.removeAttribute( 'data-hover' );
            shownMark = marks[ nearest ].mark;
            shownMark?.setAttribute( 'data-hover', '' );
            tip.hidden = false;

            const left = markX / geometry.width * box.width;

            tip.style.left = Math.round( Math.min( Math.max( left, 70 ), box.width - 70 ) ) + 'px';
        } );
    }

    // ---- A route, drawn as a line from its points: no map, since a map's tiles come from the network.

    function readPoint( point )
    {
        const pair = Array.isArray( point ) ? { lat: point[ 0 ], lon: point[ 1 ] } : isRecord( point ) ? { lat: point.lat, lon: point.lon } : null;

        need( 'route', pair !== null && Number.isFinite( pair.lat ) && Number.isFinite( pair.lon ) && Math.abs( pair.lat ) <= 90 && Math.abs( pair.lon ) <= 180,
            'a point is [latitude, longitude] or { lat, lon }, in degrees: ' + JSON.stringify( point ) );

        return pair;
    }

    function route( options )
    {
        need( 'route', isRecord( options ), 'give it { points }, with height and unit if wanted' );

        const { height = 260, unit = 'km' } = options;

        need( 'route', Array.isArray( options.points ) && options.points.length >= 2, 'a route needs two points or more' );
        need( 'route', unit === 'km' || unit === 'mi', 'unit is "km" or "mi"' );
        need( 'route', typeof height === 'number' && height >= 120 && height <= 800, 'height is between 120 and 800' );

        const points = options.points.map( readPoint );
        const middle = points.reduce( ( sum, point ) => sum + point.lat, 0 ) / points.length;
        const squeeze = Math.cos( middle * Math.PI / 180 );
        const projected = points.map( ( point ) => ( { x: point.lon * squeeze, y: -point.lat } ) );
        const xs = projected.map( ( point ) => point.x );
        const ys = projected.map( ( point ) => point.y );
        const left = Math.min( ...xs );
        const top = Math.min( ...ys );
        const wide = Math.max( Math.max( ...xs ) - left, 1e-9 );
        const tall = Math.max( Math.max( ...ys ) - top, 1e-9 );
        const padding = 24;
        const metresPerUnit = unit === 'km' ? 1000 : 1609.344;
        const picture = drawing( 'svg', { role: 'img', class: 'kit-route' } );

        /** A label beside a point, on the side away from the route's middle, so it does not sit on the line. */
        function label( point, middleX, text )
        {
            const outward = point.x >= middleX;

            return drawing( 'text', { x: point.x + ( outward ? 12 : -12 ), y: point.y - 10, 'text-anchor': outward ? 'start' : 'end', class: 'kit-route-label' }, text );
        }

        /** The route drawn @p width pixels wide, so its labels keep their size at any width. */
        function paint( width )
        {
            const scale = Math.min( ( width - 2 * padding ) / wide, ( height - 2 * padding - 20 ) / tall );
            const offsetX = ( width - wide * scale ) / 2;
            const offsetY = ( height - 20 - tall * scale ) / 2;
            const placed = projected.map( ( point ) => ( { x: offsetX + ( point.x - left ) * scale, y: offsetY + ( point.y - top ) * scale } ) );
            const path = placed.map( ( point, index ) => ( index === 0 ? 'M' : 'L' ) + point.x.toFixed( 1 ) + ' ' + point.y.toFixed( 1 ) ).join( '' );
            const start = placed[ 0 ];
            const end = placed[ placed.length - 1 ];
            const loop = Math.hypot( end.x - start.x, end.y - start.y ) < 12;
            const middleX = width / 2;

            picture.setAttribute( 'viewBox', '0 0 ' + width + ' ' + height );
            picture.setAttribute( 'aria-label', 'A route of ' + points.length + ' points' + ( loop ? ', ending where it started' : '' ) );
            picture.replaceChildren( drawing( 'path', { d: path, class: 'kit-route-line' } ) );

            if ( !loop )
                picture.append( drawing( 'circle', { cx: end.x, cy: end.y, r: 5, class: 'kit-route-end' } ), label( end, middleX, 'Finish' ) );

            picture.append( drawing( 'circle', { cx: start.x, cy: start.y, r: 6, class: 'kit-route-start' } ), label( start, middleX, loop ? 'Start and finish' : 'Start' ) );

            // A scale bar of a round length, about a quarter of the drawing wide.
            const unitsPerPixel = metresPerDegree / scale / metresPerUnit;
            const wanted = unitsPerPixel * width / 4;
            const power = Math.pow( 10, Math.floor( Math.log10( wanted ) ) );
            const length = [ 5, 2, 1 ].map( ( factor ) => factor * power ).find( ( candidate ) => candidate <= wanted ) ?? power;
            const pixels = length / unitsPerPixel;
            const barY = height - 12;

            picture.append( drawing( 'line', { x1: padding, x2: padding + pixels, y1: barY, y2: barY, class: 'kit-scale' } ),
                drawing( 'text', { x: padding + pixels + 8, y: barY + 4, class: 'kit-axis' }, ( length < 1 ? Number( length.toPrecision( 1 ) ) : length ) + ' ' + unit ) );
        }

        const holder = element( 'div', 'kit-route-holder' );

        paint( chartWidth );
        holder.append( picture );
        followWidth( holder, paint );

        return holder;
    }

    // ---- Pages: an app's tabs in a column at its right, and an item's own page, opened from a row and left by Back
    // (AssistantProjectApps.md 4.7). Every page shown is told to the window, so Mila knows where the person is.

    const navigation = { pages: null, history: [], area: null, tabs: null, initialized: false, untold: null };

    function pages( root, list, options = {} )
    {
        need( 'pages', navigation.pages === null, 'an app has one set of pages' );
        need( 'pages', root !== null && typeof root === 'object' && 'nodeType' in root, 'its first argument is the element start gave the app' );
        need( 'pages', Array.isArray( list ) && list.some( ( page ) => isRecord( page ) && page.of === undefined ),
            'its second argument is a list of pages { id, name, draw }, at least one a tab' );

        const known = new Map();

        for ( const page of list )
        {
            need( 'pages', isRecord( page ) && isText( page.id ) && /^[a-z][a-z0-9-]{0,39}$/.test( page.id ) && isText( page.name )
                && typeof page.draw === 'function', 'each page is { id, name, draw }, its id a short lowercase word' );
            need( 'pages', !known.has( page.id ), 'two pages are called "' + page.id + '"' );
            need( 'pages', page.about === undefined || typeof page.about === 'function',
                'a page\'s about is a function of its params, giving the words that tell Mila what is shown' );
            known.set( page.id, page );
        }

        // The tabs' ids are named in the refusal: told only that a name "is not one", Mila tried a tab's name, then the
        // same again, and ran out of tries (Todd's household spending run, 2026-12-13).
        const tabIds = list.filter( ( page ) => page.of === undefined ).map( ( page ) => '"' + page.id + '"' ).join( ', ' );

        for ( const page of list )
        {
            need( 'pages', page.of === undefined || ( known.has( page.of ) && known.get( page.of ).of === undefined ),
                'page "' + page.id + '" names in "of" the id of the tab it opens from, and "' + page.of + '" is not one: the tabs\' ids are '
                + tabIds );

            // A tab is drawn with no params, so a page drawn from them is an item's, listed as a tab it cannot fill
            // (first run, 2026-12-12: a transaction's page beside Overview and History).
            need( 'pages', page.of !== undefined || page.draw.length < 2,
                'page "' + page.id + '" draws from params, so it is an item\'s page: name in "of" the tab it opens from' );

            // And the other way: a page that takes no params is a page of its own, so a tab. Mila made two such pages
            // "of" a Home that opened neither, so no one could reach them, and the check, drawing tabs only, never drew
            // them (Todd's Ants app, 2026-12-15).
            need( 'pages', page.of === undefined || page.draw.length >= 2,
                'page "' + page.id + '" takes no params, so it is a page of its own: leave out "of" and it is a tab' );
        }

        const first = options.first ?? list.find( ( page ) => page.of === undefined ).id;

        need( 'pages', known.has( first ) && known.get( first ).of === undefined, 'first names a tab' );

        const layout = element( 'div', 'kit-paged' );
        const area = element( 'div', 'kit-page-area' );
        const tabs = element( 'nav', 'kit-tabs' );

        tabs.setAttribute( 'aria-label', 'Pages' );

        for ( const page of list )
        {
            if ( page.of !== undefined )
                continue;

            const tab = element( 'button', 'kit-tab', page.name );

            tab.type = 'button';
            tab.dataset.page = page.id;
            tab.addEventListener( 'click', () => open( page.id ) );
            tabs.append( tab );
        }

        layout.append( area, tabs );
        root.append( layout );
        navigation.pages = known;
        navigation.area = area;
        navigation.tabs = tabs;

        return open( first );
    }

    /** @p failed, the error a page's draw threw: Mila is told the page could not be drawn, and why, in place of its about. */
    function tellMila( page, params, failed = null )
    {
        let text = surroundings.app + ' is showing its ' + page.name + ' page.';

        try
        {
            if ( failed !== null )
                text = surroundings.app + '\'s ' + page.name + ' page could not be drawn: ' + ( failed instanceof Error ? failed.message : String( failed ) );
            else if ( page.about !== undefined )
                text = String( page.about( params ) );
        }
        catch
        {
            // The plain words stand: what the page is about is a courtesy to Mila, never a reason to fail the page.
        }

        // The tabs too, so the window's check can draw each before a version is kept (AssistantProjectApps.md 4.6).
        const tabs = Array.from( navigation.pages.values() ).filter( ( each ) => each.of === undefined ).map( ( each ) => each.id );
        const context = { content: [ { type: 'text', text: text.slice( 0, 2000 ) } ], structuredContent: { page: page.id, params, tabs } };

        // Nothing of the app's own is sent before it says it is initialized, as MCP Apps requires; the latest waits.
        if ( !navigation.initialized )
        {
            navigation.untold = context;

            return;
        }

        request( 'ui/update-model-context', context );
    }

    async function show()
    {
        const entry = navigation.history[ navigation.history.length - 1 ];
        const page = navigation.pages.get( entry.id );
        const holder = element( 'section', 'kit-page' );
        const body = element( 'div', 'kit-page-body' );

        for ( const tab of navigation.tabs.children )
        {
            if ( tab.dataset.page === navigation.history[ 0 ].id )
                tab.setAttribute( 'aria-current', 'page' );
            else
                tab.removeAttribute( 'aria-current' );
        }

        if ( navigation.history.length > 1 )
        {
            const back = element( 'button', 'kit-back', '← ' + navigation.pages.get( navigation.history[ navigation.history.length - 2 ].id ).name );

            back.type = 'button';
            back.addEventListener( 'click', () => goBack() );
            holder.append( back );
        }

        holder.append( body );
        navigation.area.replaceChildren( holder );

        if ( typeof scrollTo === 'function' )
            scrollTo( 0, 0 );

        let failed = null;

        try
        {
            await page.draw( body, entry.params );
        }
        catch ( error )
        {
            failed = error;
            problem( body, error, 'page' );
        }

        tellMila( page, entry.params, failed );
    }

    /** Shows the page @p id: a tab starts its own history, an item's page goes on top of the tab it opens from. */
    function open( id, params = {} )
    {
        need( 'open', navigation.pages !== null, 'the app has no pages; make them with kit.pages' );
        need( 'open', navigation.pages.has( id ), 'there is no page called "' + id + '"' );
        need( 'open', isRecord( params ), 'params is an object' );

        const page = navigation.pages.get( id );

        if ( page.of === undefined )
            navigation.history = [ { id, params } ];
        else
        {
            if ( navigation.history.length === 0 || navigation.history[ 0 ].id !== page.of )
                navigation.history = [ { id: page.of, params: {} } ];

            navigation.history.push( { id, params } );
        }

        return show();
    }

    function goBack()
    {
        if ( navigation.pages === null || navigation.history.length < 2 )
            return Promise.resolve();

        navigation.history.pop();

        return show();
    }

    // ---- The app's conversation with the window, in MCP Apps' protocol.

    let started = false;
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

    /**
     * One of the project's data tools, called through the window (AssistantProjectApps.md 4.4): resolves with its result,
     * or throws an Error saying why it was refused. Only the tools the app's app.json names are answered.
     */
    async function call( name, args = {} )
    {
        need( 'call', started, 'kit.start comes first' );
        need( 'call', isText( name ), 'its first argument is the tool\'s name, such as "list_records"' );
        need( 'call', isRecord( args ), 'its second argument is an object of the tool\'s arguments' );

        const answer = await request( 'tools/call', { name, arguments: args } );
        const result = answer.result;

        if ( answer.error !== undefined || !isRecord( result ) )
            throw new Error( 'kit.call( ' + name + ' ): ' + ( answer.error?.message ?? 'no result' ) );

        if ( result.isError === true )
            throw new Error( 'kit.call( ' + name + ' ): ' + ( result.content?.[ 0 ]?.text ?? 'refused' ) );

        if ( isRecord( result.structuredContent ) )
            return result.structuredContent;

        return JSON.parse( result.content?.[ 0 ]?.text ?? 'null' );
    }

    function applyContext( context )
    {
        if ( !isRecord( context ) )
            return;

        const variables = context.styles?.variables ?? {};

        for ( const [ name, value ] of Object.entries( variables ) )
        {
            if ( name.startsWith( '--' ) && typeof value === 'string' )
                document.documentElement.style.setProperty( name, value );
        }

        if ( context.theme === 'light' || context.theme === 'dark' )
            document.documentElement.dataset.theme = context.theme;

        if ( isText( context.locale ) )
            surroundings.locale = context.locale;

        if ( isText( context.timeZone ) )
            surroundings.timeZone = context.timeZone;
    }

    function onMessage( event )
    {
        const message = event.data;

        if ( event.source !== parent || !isRecord( message ) || message.jsonrpc !== '2.0' )
            return;

        if ( message.method === undefined )
        {
            waiting.get( message.id )?.( message );
            waiting.delete( message.id );

            return;
        }

        if ( message.method === 'ui/notifications/host-context-changed' )
            applyContext( message.params );

        // Mila showing the app a page: when the person asks, and when the app opens again where they were.
        if ( message.method === 'ui/notifications/tool-input' && navigation.pages !== null )
        {
            const given = message.params?.arguments;

            if ( isRecord( given ) && isText( given.page ) && navigation.pages.has( given.page ) )
                open( given.page, isRecord( given.params ) ? given.params : {} );
        }

        if ( message.method === 'ui/resource-teardown' )
            parent.postMessage( { jsonrpc: '2.0', id: message.id, result: {} }, '*' );
    }

    /** What went wrong, shown in the app's place and told to the window, which records it. */
    function problem( root, error, what = 'app' )
    {
        const text = error instanceof Error ? error.message : String( error );
        const box = element( 'div', 'kit-problem' );

        // The kit's words are for Mila and the window's log, not the person (Todd, 2026-12-12: no engine terms on screen);
        // the person's are the window's (Todd, 2026-12-16). The logger says which failed, so the window can put its own
        // message and button in place of an app that drew nothing, and leave an app whose other pages work.
        box.append( element( 'strong', null, what === 'app' ? 'There was a problem opening the app.' : 'There was a problem opening this page.' ) );
        root.replaceChildren( box );
        notify( 'notifications/message', { level: 'error', logger: what === 'app' ? 'kit-app' : 'kit-page', data: text } );
    }

    /**
     * Starts the app: says hello to the window, takes its theme, locale and size, and calls @p draw with the element to
     * draw into and the window's context. Called once, by the app's own script.
     */
    function start( about, draw )
    {
        need( 'start', !started, 'the app is started once' );
        need( 'start', isRecord( about ) && isText( about.name ), 'its first argument is { name, version }' );
        need( 'start', typeof draw === 'function', 'its second argument is the function that draws the app' );
        started = true;
        surroundings.app = about.name;

        const root = element( 'main', 'kit-app' );

        document.body.append( root );
        addEventListener( 'message', onMessage );

        return ( async () =>
        {
            const answer = await request( 'ui/initialize', { appInfo: { name: about.name, version: String( about.version ?? '1' ) },
                appCapabilities: { availableDisplayModes: [ 'inline' ] }, protocolVersion } );
            const context = answer.result?.hostContext ?? {};

            applyContext( context );

            try
            {
                await draw( root, { locale: surroundings.locale, timeZone: surroundings.timeZone, theme: context.theme } );
            }
            catch ( error )
            {
                problem( root, error );
            }

            notify( 'ui/notifications/initialized', {} );
            navigation.initialized = true;

            if ( navigation.untold !== null )
            {
                request( 'ui/update-model-context', navigation.untold );
                navigation.untold = null;
            }

            if ( typeof ResizeObserver === 'function' )
            {
                new ResizeObserver( () => notify( 'ui/notifications/size-changed',
                    { width: document.documentElement.scrollWidth, height: document.documentElement.scrollHeight } ) ).observe( document.body );
            }
        } )();
    }

    // An error the app's own script did not catch -- a script that does not parse, a name not defined -- is told to the
    // window as the kit's own errors are, so a version being checked is refused with it (AssistantProjectApps.md 4.6).
    if ( typeof addEventListener === 'function' )
    {
        addEventListener( 'error', ( event ) =>
        {
            const message = String( event.message ?? event.error ?? 'An error' );

            // The browser's note that a resize was put off to the next frame is no error of the app's, and whether it
            // comes depends on timing: told, it refused good versions at random (frame checks, 2026-12-12).
            if ( message.startsWith( 'ResizeObserver loop' ) )
                return;

            notify( 'notifications/message', { level: 'error', logger: 'app', data: message } );
        } );
        addEventListener( 'unhandledrejection', ( event ) => notify( 'notifications/message', { level: 'error', logger: 'app',
            data: 'Uncaught (in promise) ' + String( event.reason?.message ?? event.reason ) } ) );
    }

    globalThis.kit = Object.freeze( {
        version,
        KitError,
        start,
        call,
        format: Object.freeze( format ),
        section,
        row,
        note,
        figure,
        figures,
        table,
        list,
        bars,
        form,
        chart,
        route,
        pages,
        open,
        back: goBack
    } );
} )();
