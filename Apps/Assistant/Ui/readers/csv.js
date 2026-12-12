// A table (.csv, RFC 4180 and the files spreadsheets write): its columns, what each holds, and its rows, numbers as
// numbers. The separator is the one of comma, semicolon, tab or bar that splits the first lines most evenly; the first
// row names the columns.

defineReader( {
    name: 'csv',
    version: 1,
    read( bytes, name )
    {
        const text = readerText( bytes ).replace( /\r\n?/g, '\n' );

        if ( text.trim() === '' )
            throw new Error( 'The file is empty.' );

        /** Every row, fields split by @p separator, a quoted field holding separators, quotes ("") and new lines. */
        function rows( separator )
        {
            const found = [];
            let row = [];
            let field = '';
            let quoted = false;

            for ( let index = 0; index < text.length; index = index + 1 )
            {
                const character = text[ index ];

                if ( quoted )
                {
                    if ( character === '"' && text[ index + 1 ] === '"' )
                    {
                        field = field + '"';
                        index = index + 1;
                    }
                    else if ( character === '"' )
                        quoted = false;
                    else
                        field = field + character;

                    continue;
                }

                if ( character === '"' && field === '' )
                    quoted = true;
                else if ( character === separator )
                {
                    row.push( field );
                    field = '';
                }
                else if ( character === '\n' )
                {
                    row.push( field );
                    found.push( row );
                    row = [];
                    field = '';
                }
                else
                    field = field + character;
            }

            if ( field !== '' || row.length > 0 )
            {
                row.push( field );
                found.push( row );
            }

            return found.filter( ( line ) => !( line.length === 1 && line[ 0 ].trim() === '' ) );
        }

        // The separator that gives the first lines the same number of fields, the most of them.
        const sample = text.split( '\n' ).slice( 0, 20 ).join( '\n' );
        let separator = ',';
        let best = -1;

        for ( const candidate of [ ',', ';', '\t', '|' ] )
        {
            const counts = sample.split( '\n' ).filter( ( line ) => line.trim() !== '' ).map( ( line ) => line.split( candidate ).length );
            const steady = counts.length > 0 && counts.every( ( count ) => count === counts[ 0 ] );
            const score = steady ? counts[ 0 ] : 0;

            if ( score > best && counts[ 0 ] > 1 )
            {
                best = score;
                separator = candidate;
            }
        }

        const table = rows( separator );
        const header = table[ 0 ].map( ( cell, index ) => cell.trim() || 'Column ' + ( index + 1 ) );
        const body = table.slice( 1 );
        const numberPattern = /^[+-]?(\d+([.,]\d+)?|\.\d+)([eE][+-]?\d+)?$/;
        const datePattern = /^\d{4}-\d{2}-\d{2}([ T]\d{2}:\d{2}(:\d{2}(\.\d+)?)?(Z|[+-]\d{2}:?\d{2})?)?$|^\d{1,2}[/.]\d{1,2}[/.]\d{2,4}( \d{1,2}:\d{2}(:\d{2})?)?$/;

        const columns = header.map( ( columnName, index ) =>
        {
            const cells = body.map( ( line ) => ( line[ index ] ?? '' ).trim() ).filter( ( cell ) => cell !== '' );
            const numbers = cells.every( ( cell ) => numberPattern.test( cell ) );
            const dates = !numbers && cells.length > 0 && cells.every( ( cell ) => datePattern.test( cell ) && Number.isFinite( Date.parse( cell ) ) );
            const type = cells.length === 0 ? 'empty' : numbers ? 'number' : dates ? 'date' : 'text';
            const column = { name: columnName, type, filled: cells.length };

            if ( type === 'number' )
            {
                const values = cells.map( ( cell ) => Number( cell.replace( ',', '.' ) ) );

                column.min = values.reduce( ( least, value ) => Math.min( least, value ) );
                column.max = values.reduce( ( most, value ) => Math.max( most, value ) );
            }
            else if ( type === 'date' )
            {
                const times = cells.map( ( cell ) => Date.parse( cell ) ).sort( ( left, right ) => left - right );

                column.min = new Date( times[ 0 ] ).toISOString();
                column.max = new Date( times[ times.length - 1 ] ).toISOString();
            }

            return column;
        } );

        const typed = body.map( ( line ) => header.map( ( _, index ) =>
        {
            const cell = ( line[ index ] ?? '' ).trim();

            if ( cell === '' )
                return null;

            return columns[ index ].type === 'number' ? Number( cell.replace( ',', '.' ) ) : cell;
        } ) );

        const dated = columns.find( ( column ) => column.type === 'date' );

        return {
            kind: 'table',
            title: name.replace( /\.csv$/i, '' ),
            when: dated === undefined ? null : { start: dated.min, end: dated.max },
            summary: {
                rows: body.length,
                columns,
                separator: separator === '\t' ? 'tab' : separator,
                uneven_rows: body.filter( ( line ) => line.length !== header.length ).length
            },
            content: { columns: header, rows: typed }
        };
    }
} );
