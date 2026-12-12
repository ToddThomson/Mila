// A calendar file (.ics, RFC 5545): its events, each with its title, its time, where it is and how it repeats.
// A time given in a named zone is turned into an instant by the frame's own zone data; a zone it does not know (a
// Windows name, say) is kept as written, its instant left unknown rather than guessed.

defineReader( {
    name: 'ics',
    version: 1,
    read( bytes, name )
    {
        const text = readerText( bytes ).replace( /\r\n?/g, '\n' ).replace( /\n[ \t]/g, '' );

        if ( !/^BEGIN:VCALENDAR$/m.test( text ) )
            throw new Error( 'This is not a calendar file: it has no BEGIN:VCALENDAR.' );

        const unescape = ( value ) => value.replace( /\\([\\;,nN])/g, ( _, character ) => ( character === 'n' || character === 'N' ? '\n' : character ) );

        function property( line )
        {
            // NAME;PARAM=VALUE;PARAM="VA:LUE":value -- the first colon outside quotes ends the name and its parameters.
            let quoted = false;
            let colon = -1;

            for ( let index = 0; index < line.length; index = index + 1 )
            {
                if ( line[ index ] === '"' )
                    quoted = !quoted;
                else if ( line[ index ] === ':' && !quoted )
                {
                    colon = index;
                    break;
                }
            }

            if ( colon < 0 )
                return null;

            const [ key, ...parameters ] = line.slice( 0, colon ).split( ';' );
            const options = {};

            for ( const parameter of parameters )
            {
                const equals = parameter.indexOf( '=' );

                if ( equals > 0 )
                    options[ parameter.slice( 0, equals ).toUpperCase() ] = parameter.slice( equals + 1 ).replace( /^"|"$/g, '' );
            }

            return { key: key.toUpperCase(), options, value: line.slice( colon + 1 ) };
        }

        /** The UTC instant of a wall time in a named zone, or null when the frame does not know the zone. */
        function inZone( year, month, day, hour, minute, second, zone )
        {
            let format;

            try
            {
                format = new Intl.DateTimeFormat( 'en-US', { timeZone: zone, hourCycle: 'h23', year: 'numeric', month: 'numeric',
                    day: 'numeric', hour: 'numeric', minute: 'numeric', second: 'numeric' } );
            }
            catch
            {
                return null;
            }

            const wall = Date.UTC( year, month - 1, day, hour, minute, second );
            let guess = wall;

            // Twice, so a guess on the far side of a change of offset settles.
            for ( let pass = 0; pass < 2; pass = pass + 1 )
            {
                const parts = Object.fromEntries( format.formatToParts( new Date( guess ) ).map( ( part ) => [ part.type, Number( part.value ) ] ) );
                const shown = Date.UTC( parts.year, parts.month - 1, parts.day, parts.hour, parts.minute, parts.second );

                guess = guess + ( wall - shown );
            }

            return guess;
        }

        /** `{ at, all_day, zone, written }`: `at` an ISO instant, or a date for a whole day, or null when unknown. */
        function time( found )
        {
            if ( found === undefined )
                return null;

            const value = found.value.trim();
            const date = /^(\d{4})(\d{2})(\d{2})$/.exec( value );

            if ( date !== null || found.options.VALUE === 'DATE' )
            {
                const parts = date ?? /^(\d{4})(\d{2})(\d{2})/.exec( value );

                return parts === null ? { at: null, all_day: true, zone: null, written: value }
                    : { at: parts[ 1 ] + '-' + parts[ 2 ] + '-' + parts[ 3 ], all_day: true, zone: null, written: value };
            }

            const moment = /^(\d{4})(\d{2})(\d{2})T(\d{2})(\d{2})(\d{2})(Z?)$/.exec( value );

            if ( moment === null )
                return { at: null, all_day: false, zone: found.options.TZID ?? null, written: value };

            const [ , year, month, day, hour, minute, second, utc ] = moment.map( ( part, index ) => ( index === 0 || index === 7 ? part : Number( part ) ) );

            if ( utc === 'Z' )
                return { at: new Date( Date.UTC( year, month - 1, day, hour, minute, second ) ).toISOString(), all_day: false, zone: 'UTC', written: value };

            const zone = found.options.TZID ?? null;

            if ( zone === null )
            {
                // Floating: the same wall time wherever the person is, read in the frame's own zone.
                return { at: new Date( year, month - 1, day, hour, minute, second ).toISOString(), all_day: false, zone: null, written: value };
            }

            const instant = inZone( year, month, day, hour, minute, second, zone );

            return { at: instant === null ? null : new Date( instant ).toISOString(), all_day: false, zone, written: value };
        }

        const events = [];
        let calendar = '';
        let current = null;
        let depth = 0;

        for ( const line of text.split( '\n' ) )
        {
            const found = property( line );

            if ( found === null )
                continue;

            if ( found.key === 'BEGIN' )
            {
                depth = depth + 1;

                if ( found.value.toUpperCase() === 'VEVENT' )
                    current = { properties: {}, depth };

                continue;
            }

            if ( found.key === 'END' )
            {
                if ( current !== null && found.value.toUpperCase() === 'VEVENT' )
                {
                    events.push( current.properties );
                    current = null;
                }

                depth = depth - 1;
                continue;
            }

            if ( current !== null && depth === current.depth )
            {
                // The first of a property wins; an event's alarms and the like are a level deeper and are left out.
                if ( current.properties[ found.key ] === undefined )
                    current.properties[ found.key ] = found;
            }
            else if ( current === null && found.key === 'X-WR-CALNAME' )
                calendar = unescape( found.value );
        }

        const textOf = ( properties, key ) => ( properties[ key ] === undefined ? null : unescape( properties[ key ].value ) );

        const made = events.map( ( properties ) =>
        {
            const start = time( properties.DTSTART );
            const end = time( properties.DTEND ) ?? ( properties.DURATION === undefined ? null : { duration: properties.DURATION.value } );

            return {
                uid: textOf( properties, 'UID' ),
                title: textOf( properties, 'SUMMARY' ) ?? '',
                start,
                end,
                location: textOf( properties, 'LOCATION' ),
                description: textOf( properties, 'DESCRIPTION' ),
                repeats: properties.RRULE === undefined ? null : properties.RRULE.value,
                organizer: properties.ORGANIZER === undefined ? null : properties.ORGANIZER.value.replace( /^mailto:/i, '' ),
                status: textOf( properties, 'STATUS' )
            };
        } );

        const instants = made.flatMap( ( event ) => [ event.start?.at, event.end?.at ] ).filter( ( at ) => typeof at === 'string' ).sort();

        return {
            kind: 'calendar',
            title: calendar || ( made.length === 1 ? made[ 0 ].title : name.replace( /\.ics$/i, '' ) ),
            when: instants.length === 0 ? null : { start: instants[ 0 ], end: instants[ instants.length - 1 ] },
            summary: {
                calendar: calendar || null,
                events: made.length,
                repeating: made.filter( ( event ) => event.repeats !== null ).length,
                first: made.length === 0 ? null : made[ 0 ].title,
                unknown_zones: [ ...new Set( made.filter( ( event ) => event.start !== null && event.start.at === null && event.start.zone !== null ).map( ( event ) => event.start.zone ) ) ]
            },
            content: { events: made }
        };
    }
} );
