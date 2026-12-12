// A stand-in for the few parts of the DOM the app kit uses (app-kit/kit.js), so the kit's own script runs in Node: elements
// that hold children, attributes, text and listeners, and can be searched by tag or class.

class FakeNode
{
    constructor( tagName, namespaceURI )
    {
        this.nodeType = 1;
        this.tagName = tagName.toUpperCase();
        this.namespaceURI = namespaceURI;
        this.children = [];
        this.attributes = new Map();
        this.className = '';
        this.dataset = {};
        this.hidden = false;
        this.value = '';
        this.listeners = new Map();
        this.ownText = '';
        this.parent = null;
        const properties = new Map();

        this.style = {
            setProperty: ( name, value ) => properties.set( name, value ),
            getPropertyValue: ( name ) => properties.get( name ) ?? ''
        };
    }

    append( ...nodes )
    {
        for ( const node of nodes )
        {
            const child = typeof node === 'string' ? new FakeText( node ) : node;

            child.parent = this;
            this.children.push( child );
        }
    }

    replaceChildren( ...nodes )
    {
        this.children = [];
        this.append( ...nodes );
    }

    remove()
    {
        if ( this.parent !== null )
            this.parent.children = this.parent.children.filter( ( child ) => child !== this );
    }

    setAttribute( name, value )
    {
        this.attributes.set( name, String( value ) );

        if ( name === 'class' )
            this.className = String( value );
    }

    getAttribute( name )
    {
        return name === 'class' ? this.className : this.attributes.get( name ) ?? null;
    }

    removeAttribute( name )
    {
        this.attributes.delete( name );
    }

    addEventListener( type, listener )
    {
        const list = this.listeners.get( type ) ?? [];

        list.push( listener );
        this.listeners.set( type, list );
    }

    dispatch( type, event = {} )
    {
        let prevented = false;
        const given = { ...event, type, preventDefault: () => { prevented = true; } };

        for ( const listener of this.listeners.get( type ) ?? [] )
            listener( given );

        return prevented;
    }

    get textContent()
    {
        return this.ownText + this.children.map( ( child ) => child.textContent ).join( '' );
    }

    set textContent( text )
    {
        this.children = [];
        this.ownText = String( text );
    }

    /** Every element below this one, in document order. */
    descendants()
    {
        return this.children.flatMap( ( child ) => child.nodeType === 1 ? [ child, ...child.descendants() ] : [] );
    }

    /** Elements below with tag @p tag, or with class @p tag when it starts with a dot. */
    all( selector )
    {
        return this.descendants().filter( ( node ) => selector.startsWith( '.' )
            ? node.className.split( /\s+/ ).includes( selector.slice( 1 ) )
            : node.tagName === selector.toUpperCase() );
    }

    one( selector )
    {
        return this.all( selector )[ 0 ] ?? null;
    }
}

class FakeText
{
    constructor( text )
    {
        this.nodeType = 3;
        this.textContent = text;
        this.parent = null;
    }
}

/** A document whose body and root element are fake nodes. */
export function createFakeDocument()
{
    const documentElement = new FakeNode( 'html' );
    const body = new FakeNode( 'body' );

    documentElement.append( body );

    return {
        documentElement,
        body,
        createElement: ( tag ) => new FakeNode( tag, 'http://www.w3.org/1999/xhtml' ),
        createElementNS: ( namespace, tag ) => new FakeNode( tag, namespace )
    };
}
