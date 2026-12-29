// The page's one way to the session: send( message ), onMessage( handler ), pathForFile( file ) and
// keepPicture( file ).
// The window's bridge when the page is hosted (window.mila, from the preload script), and the
// in-page mock session otherwise. Nothing else in the page knows which it has.

function bridgeTransport( bridge )
{
    return {
        send: ( message ) => bridge.send( message ),
        onMessage: ( handler ) => bridge.onMessage( handler ),
        pathForFile: ( file ) => bridge.pathForFile( file ),
        keepPicture: async ( file ) => bridge.keepPicture( await file.arrayBuffer() ),
        development: null
    };
}

/**
 * Every message crosses as JSON, as it would over the bridge, so a message the real session
 * could not carry fails here too.
 */
function roundTrip( message )
{
    const text = JSON.stringify( message );

    return JSON.parse( text );
}

async function mockTransport( location )
{
    const module = await import( './mock/session.js' );
    const scenarioModule = await import( './mock/scenarios.js' );
    const parameters = new URLSearchParams( location.search );
    const requested = parameters.get( 'scenario' );
    const handlers = [];

    function deliver( message )
    {
        const copy = roundTrip( message );

        for ( const handler of handlers )
            handler( copy );
    }

    function schedule( callback, milliseconds )
    {
        return setTimeout( callback, milliseconds );
    }

    function cancel( handle )
    {
        clearTimeout( handle );
    }

    function now()
    {
        return Date.now();
    }

    const options = { scenario: requested === null ? 1 : requested, emit: deliver, schedule, cancel, now };
    const session = module.createMockSession( options );

    // With no window, as in a browser, the transport says what the window would on ready: who is signed in, the
    // app's version and the licences it carries; and it answers licence.open as the window does.
    const licences = [
        { id: '1', name: 'Electron' },
        { id: '2', name: 'Chromium' },
        { id: '3', name: 'nlohmann/json' }
    ];
    const about = { v: 1, type: 'about', user_name: 'Alex Morgan', version: '0.21.0', licences };

    function openLicence( id )
    {
        // Chromium's opens in the browser, so nothing comes back.
        if ( id === '2' || !licences.some( ( entry ) => entry.id === id ) )
            return;

        const text = 'MIT License\n\nCopyright (c) the ' + licences.find( ( entry ) => entry.id === id ).name + ' authors\n\n'
            + 'Permission is hereby granted, free of charge, to any person obtaining a copy of this software.';

        deliver( { v: 1, type: 'licence.text', id, text, problem: null } );
    }

    function send( message )
    {
        const copy = roundTrip( message );
        const handleLater = () => session.handle( copy );

        if ( copy.type === 'licence.open' )
        {
            setTimeout( () => openLicence( copy.id ), 0 );

            return;
        }

        if ( copy.type === 'ready' )
            setTimeout( () => deliver( about ), 0 );

        setTimeout( handleLater, 0 );
    }

    function onMessage( handler )
    {
        handlers.push( handler );
    }

    function pathForFile( file )
    {
        // A picture pasted without a file, which Chromium names so, has no path.
        return file.name === 'image.png' ? null : '/mock/' + file.name;
    }

    const listing = scenarioModule.scenarios.map( ( scenario ) => ( { number: scenario.number, title: scenario.title } ) );

    const sample = session.scenario.sample === undefined ? null : session.scenario.sample;

    const development = {
        scenarios: listing,
        scenario: session.scenario.number,
        prompt: session.scenario.prompt,
        sample,
        sampleUrl: sample === null ? null : 'mock/' + sample.name,
        autoplay: parameters.get( 'autoplay' ) !== null
    };

    const keepPicture = async () => '/mock/pasted.png';

    return { send, onMessage, pathForFile, keepPicture, development };
}

export async function createTransport( location )
{
    if ( window.mila !== undefined )
        return bridgeTransport( window.mila );

    return mockTransport( location );
}
