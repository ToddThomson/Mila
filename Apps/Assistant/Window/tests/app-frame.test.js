// What holds a project's app (AssistantProjectApps.md 4.5): its scheme serves the proxy's two files for a project and
// nothing else, frames inside the page go nowhere but there, the policy is MCP Apps' with no way out, and the window
// holds WebRTC to a proxy that refuses. What Electron does with them is checked in the window (tests/frame-checks).

import { test } from 'node:test';
import assert from 'node:assert/strict';
import { appProxyUrl, appFile, frameMayLoad, appFramePolicy, refusingProxy, refuseNetwork, webRtcPolicy } from '../src/app-frame.js';

test( 'a project\'s app is on an origin of its own, named by the project', () =>
{
    assert.equal( appProxyUrl( 'project-20261211101500-a1b2c3' ), 'mila-app://project-20261211101500-a1b2c3/proxy.html' );
    assert.equal( appProxyUrl( 'project-mock-running' ), 'mila-app://project-mock-running/proxy.html' );

    for ( const id of [ '', 'conversation-1', 'Project-A', 'project-a/b', 'project-a.evil', null, 42 ] )
        assert.equal( appProxyUrl( id ), null, String( id ) );
} );

test( 'the scheme serves the proxy\'s page and script and nothing else', () =>
{
    assert.equal( appFile( 'mila-app://project-a/proxy.html' ), 'proxy.html' );
    assert.equal( appFile( 'mila-app://project-a/proxy.js' ), 'proxy.js' );

    for ( const url of [ 'mila-app://project-a/', 'mila-app://project-a/app.js', 'mila-app://project-a/../index.html',
        'mila-app://project-a/%2e%2e/index.html', 'mila-app://project-a/proxy.html?x=1', 'mila-app://other/proxy.html',
        'mila://app/proxy.html', 'https://project-a/proxy.html', 'not a url' ] )
        assert.equal( appFile( url ), null, url );
} );

test( 'a frame inside the page goes only to an app\'s proxy and the app within it', () =>
{
    for ( const url of [ 'mila-app://project-a/proxy.html', 'about:srcdoc', 'about:blank' ] )
        assert.equal( frameMayLoad( url ), true, url );

    for ( const url of [ 'http://127.0.0.1:8080/', 'https://example.com/', 'mila://app/index.html', 'data:text/html,x', 'file:///C:/x',
        'mila-app://project-a/other.html', 'javascript:alert(1)' ] )
        assert.equal( frameMayLoad( url ), false, url );
} );

test( 'the app\'s policy reaches nothing outside and allows no frame, form, worker or base of its own', () =>
{
    const directives = new Map( appFramePolicy.split( '; ' ).map( ( directive ) =>
    {
        const [ name, ...values ] = directive.split( ' ' );

        return [ name, values ];
    } ) );

    assert.deepEqual( directives.get( 'default-src' ), [ "'none'" ] );
    assert.deepEqual( directives.get( 'connect-src' ), [ "'none'" ] );

    for ( const name of [ 'frame-src', 'worker-src', 'object-src', 'form-action', 'base-uri' ] )
        assert.deepEqual( directives.get( name ), [ "'none'" ], name );

    for ( const name of [ 'img-src', 'media-src', 'font-src' ] )
        assert.deepEqual( directives.get( name ), [ 'data:' ], name );

    assert.doesNotMatch( appFramePolicy, /https?:|\*/ );
} );

test( 'WebRTC is held to the window\'s proxy, which is on this computer, loopback included', async () =>
{
    assert.equal( webRtcPolicy, 'disable_non_proxied_udp' );
    assert.match( refusingProxy.proxyRules, /^socks5:\/\/127\.0\.0\.1:\d+$/ );
    assert.equal( refusingProxy.proxyBypassRules, '<-loopback>' );

    const given = [];

    await refuseNetwork( { setProxy: async ( configuration ) => given.push( configuration ) } );
    assert.deepEqual( given, [ refusingProxy ] );
} );
