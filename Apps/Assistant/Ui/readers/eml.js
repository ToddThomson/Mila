// A mail message (.eml, RFC 5322 with MIME): who wrote it to whom and when, its subject, its text, and what is
// attached. An attachment is named and counted, never kept; a message with only HTML gives its text as the frame's own
// parser reads it.

defineReader( {
    name: 'eml',
    version: 1,
    read( bytes, name )
    {
        // Headers and MIME structure are read byte for byte as Latin-1, so no byte is lost before a part's own charset
        // decodes it.
        const raw = new TextDecoder( 'latin1' ).decode( bytes );

        function split( block )
        {
            const at = block.search( /\r?\n\r?\n/ );

            if ( at < 0 )
                return { head: block, body: '' };

            const gap = /\r?\n\r?\n/.exec( block.slice( at ) )[ 0 ].length;

            return { head: block.slice( 0, at ), body: block.slice( at + gap ) };
        }

        function headers( head )
        {
            const fields = {};

            for ( const line of head.replace( /\r?\n[ \t]+/g, ' ' ).split( /\r?\n/ ) )
            {
                const colon = line.indexOf( ':' );

                if ( colon <= 0 )
                    continue;

                const key = line.slice( 0, colon ).trim().toLowerCase();

                ( fields[ key ] ??= [] ).push( line.slice( colon + 1 ).trim() );
            }

            return fields;
        }

        function latin1Bytes( text )
        {
            return Uint8Array.from( text, ( character ) => character.charCodeAt( 0 ) & 0xff );
        }

        function base64Bytes( text )
        {
            const clean = text.replace( /[^A-Za-z0-9+/]/g, '' );

            return Uint8Array.from( atob( clean + '='.repeat( ( 4 - clean.length % 4 ) % 4 ) ), ( character ) => character.charCodeAt( 0 ) );
        }

        function quotedPrintableBytes( text, inHeader )
        {
            const source = inHeader ? text.replace( /_/g, ' ' ) : text.replace( /=\r?\n/g, '' );

            return latin1Bytes( source.replace( /=([0-9A-Fa-f]{2})/g, ( _, hex ) => String.fromCharCode( parseInt( hex, 16 ) ) ) );
        }

        /** Raw header text, read here as Latin-1: as UTF-8 when it is that, which most mail sent raw is. */
        function rawText( run )
        {
            if ( !/[\u0080-ÿ]/.test( run ) )
                return run;

            const asUtf8 = readerText( latin1Bytes( run ) );

            return asUtf8.includes( '�' ) ? run : asUtf8;
        }

        /** A header's text with its encoded words (RFC 2047) decoded by their own charsets, and the raw runs between. */
        function words( value )
        {
            const joined = value.replace( /(=\?[^?]+\?[bBqQ]\?[^?]*\?=)\s+(?==\?)/g, '$1' );
            const encoded = /=\?([^?]+)\?([bBqQ])\?([^?]*)\?=/g;
            let result = '';
            let from = 0;

            for ( const match of joined.matchAll( encoded ) )
            {
                const [ whole, charset, encoding, text ] = match;
                const decodedBytes = encoding.toUpperCase() === 'B' ? base64Bytes( text ) : quotedPrintableBytes( text, true );

                result = result + rawText( joined.slice( from, match.index ) ) + readerText( decodedBytes, charset.replace( /\*.*$/, '' ) );
                from = match.index + whole.length;
            }

            return result + rawText( joined.slice( from ) );
        }

        function first( fields, key )
        {
            return fields[ key ] === undefined ? null : words( fields[ key ][ 0 ] );
        }

        /** A Content-Type or Content-Disposition: its value and its parameters, by lowercase name. */
        function parameters( value )
        {
            const [ main, ...rest ] = ( value ?? '' ).split( /;(?=(?:[^"]*"[^"]*")*[^"]*$)/ );
            const found = {};

            for ( const part of rest )
            {
                const equals = part.indexOf( '=' );

                if ( equals > 0 )
                    found[ part.slice( 0, equals ).trim().toLowerCase().replace( /\*$/, '' ) ] = part.slice( equals + 1 ).trim().replace( /^"|"$/g, '' );
            }

            return { value: main.trim().toLowerCase(), ...found };
        }

        function decodeBody( body, fields )
        {
            const encoding = ( fields[ 'content-transfer-encoding' ]?.[ 0 ] ?? '7bit' ).trim().toLowerCase();

            if ( encoding === 'base64' )
                return base64Bytes( body );

            if ( encoding === 'quoted-printable' )
                return quotedPrintableBytes( body, false );

            return latin1Bytes( body );
        }

        const texts = [];
        const htmls = [];
        const attachments = [];

        function walk( block, depth )
        {
            const { head, body } = split( block );
            const fields = headers( head );
            const type = parameters( fields[ 'content-type' ]?.[ 0 ] ?? 'text/plain' );
            const disposition = parameters( fields[ 'content-disposition' ]?.[ 0 ] ?? '' );

            if ( type.value.startsWith( 'multipart/' ) && type.boundary !== undefined && depth < 10 )
            {
                const marker = '--' + type.boundary;

                for ( const part of body.split( marker ).slice( 1 ) )
                {
                    if ( part.startsWith( '--' ) )
                        break;

                    walk( part.replace( /^\r?\n/, '' ), depth + 1 );
                }

                return;
            }

            const named = disposition.filename ?? type.name ?? null;

            if ( disposition.value === 'attachment' || ( named !== null && !type.value.startsWith( 'text/' ) ) )
            {
                attachments.push( { name: named === null ? null : words( named ), type: type.value, bytes: decodeBody( body, fields ).length } );

                return;
            }

            if ( type.value === 'text/plain' )
                texts.push( readerText( decodeBody( body, fields ), type.charset ?? 'utf-8' ) );
            else if ( type.value === 'text/html' )
                htmls.push( readerText( decodeBody( body, fields ), type.charset ?? 'utf-8' ) );
        }

        const { head } = split( raw );
        const fields = headers( head );

        if ( fields.from === undefined && fields.subject === undefined && fields.date === undefined )
            throw new Error( 'This is not a mail message: it has no From, Subject or Date.' );

        walk( raw, 0 );

        let text = texts.join( '\n\n' );

        if ( text.trim() === '' && htmls.length > 0 )
            text = htmls.map( ( html ) => new DOMParser().parseFromString( html, 'text/html' ).body?.textContent ?? '' ).join( '\n\n' );

        const date = first( fields, 'date' );
        const sent = date === null ? null : Date.parse( date );
        const subject = first( fields, 'subject' ) ?? '';

        return {
            kind: 'mail',
            title: subject || name.replace( /\.eml$/i, '' ),
            when: Number.isFinite( sent ) ? { start: new Date( sent ).toISOString(), end: null } : null,
            summary: {
                from: first( fields, 'from' ),
                to: first( fields, 'to' ),
                cc: first( fields, 'cc' ),
                subject,
                date,
                message_id: first( fields, 'message-id' ),
                attachments: attachments.map( ( attachment ) => attachment.name ),
                words: text.trim() === '' ? 0 : text.trim().split( /\s+/ ).length
            },
            content: { text: text.trim(), attachments, html_only: texts.length === 0 && htmls.length > 0 }
        };
    }
} );
