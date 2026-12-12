// An activity or a route (.gpx, GPX 1.1 and 1.0): its tracks' points with their times, heights and, where the device
// wrote them, heart rate and cadence; read by the frame's own XML parser, which fetches nothing. Distance is along the
// points on a sphere; climb is the sum of rises.

defineReader( {
    name: 'gpx',
    version: 1,
    read( bytes, name )
    {
        const parsed = new DOMParser().parseFromString( readerText( bytes ), 'application/xml' );

        if ( parsed.getElementsByTagName( 'parsererror' ).length > 0 )
            throw new Error( 'The file is not well-formed XML: ' + parsed.getElementsByTagName( 'parsererror' )[ 0 ].textContent.trim().split( '\n' )[ 0 ] );

        const root = parsed.documentElement;

        if ( root.localName !== 'gpx' )
            throw new Error( 'This is not a GPX file: its root is <' + root.localName + '>.' );

        const childText = ( element, localName ) =>
        {
            for ( const child of element.children )
            {
                if ( child.localName === localName )
                    return child.textContent.trim();
            }

            return null;
        };

        /** A device's own value under a point's extensions (Garmin's TrackPointExtension writes hr and cad), by local name. */
        const extension = ( point, localName ) =>
        {
            for ( const found of point.getElementsByTagNameNS( '*', localName ) )
            {
                const value = Number( found.textContent );

                if ( Number.isFinite( value ) )
                    return value;
            }

            return null;
        };

        const radians = ( degrees ) => degrees * Math.PI / 180;

        function metresBetween( from, to )
        {
            const a = Math.sin( radians( to[ 0 ] - from[ 0 ] ) / 2 ) ** 2
                + Math.cos( radians( from[ 0 ] ) ) * Math.cos( radians( to[ 0 ] ) ) * Math.sin( radians( to[ 1 ] - from[ 1 ] ) / 2 ) ** 2;

            return 2 * 6371000 * Math.asin( Math.min( 1, Math.sqrt( a ) ) );
        }

        function pointsOf( parent, tag )
        {
            const points = [];

            for ( const point of parent.getElementsByTagNameNS( '*', tag ) )
            {
                const latitude = Number( point.getAttribute( 'lat' ) );
                const longitude = Number( point.getAttribute( 'lon' ) );

                if ( !Number.isFinite( latitude ) || !Number.isFinite( longitude ) )
                    continue;

                const height = Number( childText( point, 'ele' ) );
                const time = Date.parse( childText( point, 'time' ) ?? '' );

                points.push( [ latitude, longitude, Number.isFinite( height ) ? height : null, Number.isFinite( time ) ? time : null,
                    extension( point, 'hr' ), extension( point, 'cad' ) ] );
            }

            return points;
        }

        const tracks = [];

        for ( const track of root.getElementsByTagNameNS( '*', 'trk' ) )
            tracks.push( { name: childText( track, 'name' ), type: childText( track, 'type' ), points: pointsOf( track, 'trkpt' ) } );

        for ( const route of root.getElementsByTagNameNS( '*', 'rte' ) )
            tracks.push( { name: childText( route, 'name' ), type: 'route', points: pointsOf( route, 'rtept' ) } );

        const all = tracks.flatMap( ( track ) => track.points );

        if ( all.length === 0 )
            throw new Error( 'The file has no track or route points.' );

        let metres = 0;
        let climb = 0;

        for ( const track of tracks )
        {
            for ( let index = 1; index < track.points.length; index = index + 1 )
            {
                const from = track.points[ index - 1 ];
                const to = track.points[ index ];

                metres = metres + metresBetween( from, to );

                if ( from[ 2 ] !== null && to[ 2 ] !== null && to[ 2 ] > from[ 2 ] )
                    climb = climb + ( to[ 2 ] - from[ 2 ] );
            }
        }

        const times = all.map( ( point ) => point[ 3 ] ).filter( ( time ) => time !== null );
        const hearts = all.map( ( point ) => point[ 4 ] ).filter( ( heart ) => heart !== null );
        const start = times.length === 0 ? null : times.reduce( ( least, time ) => Math.min( least, time ) );
        const end = times.length === 0 ? null : times.reduce( ( most, time ) => Math.max( most, time ) );
        const metadata = root.getElementsByTagNameNS( '*', 'metadata' )[ 0 ];
        const title = tracks.find( ( track ) => track.name )?.name ?? ( metadata === undefined ? null : childText( metadata, 'name' ) ) ?? name.replace( /\.gpx$/i, '' );

        return {
            kind: times.length > 1 ? 'activity' : 'route',
            title,
            when: start === null ? null : { start: new Date( start ).toISOString(), end: new Date( end ).toISOString() },
            summary: {
                type: tracks.find( ( track ) => track.type && track.type !== 'route' )?.type ?? null,
                kilometres: Math.round( metres / 10 ) / 100,
                minutes: start === null ? null : Math.round( ( end - start ) / 600 ) / 100,
                climb_metres: Math.round( climb ),
                heart_average: hearts.length === 0 ? null : Math.round( hearts.reduce( ( sum, heart ) => sum + heart, 0 ) / hearts.length ),
                heart_most: hearts.length === 0 ? null : hearts.reduce( ( most, heart ) => Math.max( most, heart ) ),
                points: all.length,
                tracks: tracks.length,
                creator: root.getAttribute( 'creator' )
            },
            content: {
                fields: [ 'latitude', 'longitude', 'metres_up', 'time_ms', 'heart', 'cadence' ],
                tracks
            }
        };
    }
} );
