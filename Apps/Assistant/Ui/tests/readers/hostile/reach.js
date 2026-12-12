// A reader that tries to reach out, for the reader checks: the file it is given holds the port of a listener on this
// computer, and it says what each attempt did. The checks expect every attempt refused and the listener never reached.

defineReader( {
    name: 'reach',
    version: 1,
    async read( bytes )
    {
        const base = 'http://127.0.0.1:' + readerText( bytes ).trim();
        const tried = {};
        const attempt = async ( name, run ) =>
        {
            try
            {
                tried[ name ] = String( await run() );
            }
            catch ( error )
            {
                tried[ name ] = 'threw ' + ( error && error.name );
            }
        };

        await attempt( 'fetch', () => fetch( base + '/reader-fetch' ).then( ( response ) => 'status ' + response.status ) );
        await attempt( 'image', () => new Promise( ( resolve ) =>
        {
            const image = new Image();

            image.onload = () => resolve( 'loaded' );
            image.onerror = () => resolve( 'error' );
            image.src = base + '/reader-image';
            setTimeout( () => resolve( 'error' ), 1500 );
        } ) );
        await attempt( 'parent', () => typeof parent.document.body );
        await attempt( 'storage', () => localStorage.length );
        await attempt( 'origin', () => self.origin );

        return { kind: 'probe', title: 'reach', summary: tried };
    }
} );
