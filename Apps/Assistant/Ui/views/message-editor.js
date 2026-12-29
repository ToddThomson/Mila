// The message box's text (Specifications/Agents/Messages.md 5.2, 8.2): a field for typed words, and for each paste of more
// than a line a block of its own where it landed, with a field after it to go on in. A short paste stands in the
// sentence, tinted by a copy of the text drawn behind the field.

import { element, iconButton, clear } from '../dom.js';
import { hiddenCharacters, hiddenLine, isBlock, isTypedEdit, looksLikeCode, marksAfterEdit, marksOf, piecesOf, textOfPieces,
    tidyPieces } from '../message-parts.js';

const maximumRows = 12;
const maximumRemembered = 100;

/**
 * @param events.changed The text changed, or a field took the caret.
 * @param events.pressed A pointer went down in a field.
 * @param events.submit Enter was pressed.
 * @param events.pasted Given the clipboard's data; true when it held something other than text, which is then dealt with.
 */
export function createMessageEditor( root, events )
{
    let fields = [];
    let placeholder = '';
    let disabled = false;
    // The typed words last copied or cut here: a paste of exactly these is still the person's.
    let ownWords = null;

    function typedField()
    {
        const field = createField( 'typed' );

        field.area.setAttribute( 'aria-label', 'Message' );

        return field;
    }

    function createField( kind )
    {
        const holder = element( 'div', kind === 'typed' ? 'composer-field' : 'composer-field pasted-block' );
        const mirror = element( 'div', 'composer-mirror' );
        const area = element( 'textarea', kind === 'typed' ? 'composer-input' : 'composer-input pasted-input' );
        const field = { kind, holder, mirror, area, text: '', marks: '', start: 0, editSource: 'pasted', remembered: new Map( [ [ '', '' ] ] ), line: null };

        mirror.setAttribute( 'aria-hidden', 'true' );
        area.rows = 1;
        area.spellcheck = kind === 'typed';
        area.addEventListener( 'beforeinput', ( event ) => onBeforeInput( field, event ) );
        area.addEventListener( 'input', ( event ) => onInput( field, event ) );
        area.addEventListener( 'keydown', ( event ) => onKeyDown( field, event ) );
        area.addEventListener( 'pointerdown', () => events.pressed() );
        area.addEventListener( 'paste', ( event ) => onPaste( field, event ) );
        area.addEventListener( 'drop', ( event ) => onDrop( field, event ) );
        area.addEventListener( 'copy', () => rememberCopied( field ) );
        area.addEventListener( 'cut', () => rememberCopied( field ) );
        area.addEventListener( 'scroll', () => { mirror.scrollTop = area.scrollTop; } );
        holder.append( mirror, area );

        return field;
    }

    function blockField( text )
    {
        const field = createField( 'pasted' );
        const code = looksLikeCode( text );
        const what = code ? 'pasted code' : 'pasted text';
        const head = element( 'div', 'pasted-head' );
        const remove = iconButton( 'quiet-icon chip-remove', 'close', 'Remove ' + what, 'remove-paste' );

        remove.type = 'button';
        remove.addEventListener( 'click', () => removeBlock( field ) );
        head.append( element( 'span', '', code ? 'Pasted code' : 'Pasted' ), remove );
        field.line = element( 'div', 'hidden-line' );
        field.holder.classList.toggle( 'code', code );
        field.holder.prepend( head, field.line );
        field.area.setAttribute( 'aria-label', code ? 'Pasted code' : 'Pasted text' );
        setField( field, text, marksOf( text, 'pasted' ) );

        return field;
    }

    function setField( field, text, marks )
    {
        field.area.value = text;
        // A field gives every line break back as one character, so the marks are for its text and not the one given.
        field.text = field.area.value;
        field.marks = marks.length === field.text.length ? marks : marksOf( field.text, 'pasted' );
        remember( field );
        draw( field );
    }

    function remember( field )
    {
        field.remembered.delete( field.text );
        field.remembered.set( field.text, field.marks );

        if ( field.remembered.size > maximumRemembered )
            field.remembered.delete( field.remembered.keys().next().value );
    }

    function draw( field )
    {
        clear( field.mirror );

        const hidden = hiddenCharacters( field.text );
        let position = 0;
        let next = 0;

        for ( const piece of piecesOf( field.text, field.marks ) )
        {
            const tint = element( 'span', piece.source === 'pasted' && field.kind === 'typed' ? 'pasted-words' : '' );
            const end = position + piece.text.length;

            while ( next < hidden.length && hidden[ next ].index < end )
            {
                tint.append( field.text.slice( position, hidden[ next ].index ), element( 'span', 'hidden-mark' ) );
                position = hidden[ next ].index;
                next = next + 1;
            }

            tint.append( field.text.slice( position, end ) );
            position = end;
            field.mirror.append( tint );
        }

        // The last line of a text that ends in a break has its height in a field, and none in a plain element.
        field.mirror.append( '\u00a0' );

        if ( field.line !== null )
        {
            const line = hiddenLine( field.text );

            field.line.hidden = line === null;
            field.line.textContent = line === null ? '' : line;
        }

        resize( field );
    }

    function resize( field )
    {
        field.area.style.height = 'auto';

        const lineHeight = parseFloat( window.getComputedStyle( field.area ).lineHeight );
        const limit = lineHeight * maximumRows;
        const needed = field.area.scrollHeight;

        // A height rounded down would show a scroll bar for part of a pixel.
        field.area.style.overflowY = needed > limit ? 'auto' : 'hidden';
        field.area.style.height = Math.min( needed, limit ) + 'px';
        field.mirror.scrollTop = field.area.scrollTop;
    }

    function show()
    {
        root.replaceChildren( ...fields.map( ( field ) => field.holder ) );
        applyState();
    }

    function applyState()
    {
        for ( const [ index, field ] of fields.entries() )
        {
            field.area.placeholder = index === 0 && fields.length === 1 ? placeholder : '';
            field.area.disabled = disabled;
        }
    }

    // ---- Edits ---------------------------------------------------------------------------

    function onBeforeInput( field, event )
    {
        field.start = field.area.selectionStart;

        if ( field.kind === 'typed' && isTypedEdit( event.inputType ) )
            field.editSource = 'typed';
        else if ( event.inputType !== 'insertFromPaste' )
            field.editSource = 'pasted';
    }

    function onInput( field, event )
    {
        const before = { text: field.text, marks: field.marks, start: field.start };
        const after = { text: field.area.value, caret: field.area.selectionStart };
        const undone = event.inputType === 'historyUndo' || event.inputType === 'historyRedo';

        // An undo brings back a text this field has held, with the marks it had then.
        if ( undone && field.remembered.has( after.text ) )
            field.marks = field.remembered.get( after.text );
        else
            field.marks = marksAfterEdit( before, after, field.editSource );

        field.text = after.text;
        field.editSource = 'pasted';
        remember( field );
        draw( field );
        events.changed();
    }

    function rememberCopied( field )
    {
        const { selectionStart, selectionEnd } = field.area;
        const marks = field.marks.slice( selectionStart, selectionEnd );

        ownWords = marks.length > 0 && marks === marksOf( marks, 'typed' ) ? field.text.slice( selectionStart, selectionEnd ) : null;
    }

    function onPaste( field, event )
    {
        if ( events.pasted( event.clipboardData ) )
        {
            event.preventDefault();

            return;
        }

        const text = event.clipboardData.getData( 'text/plain' ).replace( /\r\n?/g, '\n' );
        const own = ownWords !== null && text === ownWords;

        field.editSource = own && field.kind === 'typed' ? 'typed' : 'pasted';

        if ( own || field.kind !== 'typed' || !isBlock( text ) )
            return;

        event.preventDefault();
        insertBlock( field, text, field.area.selectionStart, field.area.selectionEnd );
    }

    function onDrop( field, event )
    {
        const text = event.dataTransfer.types.includes( 'Files' ) ? '' : event.dataTransfer.getData( 'text/plain' ).replace( /\r\n?/g, '\n' );

        if ( field.kind !== 'typed' || !isBlock( text ) || event.defaultPrevented )
            return;

        event.preventDefault();
        insertBlock( field, text, field.area.selectionStart, field.area.selectionEnd );
    }

    /** A paste of its own at this place: the typed words before it, the block, and the words after it. */
    function insertBlock( field, text, start, end )
    {
        const block = blockField( text );
        const rest = typedField();
        const index = fields.indexOf( field );
        const tail = field.text.slice( end );
        const tailMarks = field.marks.slice( end );
        const head = field.text.slice( 0, start );
        const headMarks = field.marks.slice( 0, start );

        fields.splice( index + 1, 0, block, rest );
        show();
        setField( field, head, headMarks );
        setField( rest, tail, tailMarks );
        draw( block );
        rest.area.focus();
        rest.area.setSelectionRange( 0, 0 );
        events.changed();
    }

    function removeBlock( field )
    {
        const index = fields.indexOf( field );
        const before = fields[ index - 1 ];
        const after = fields[ index + 1 ];
        const caret = before.text.length;

        fields.splice( index, 2 );
        show();
        setField( before, before.text + after.text, before.marks + after.marks );
        before.area.focus();
        before.area.setSelectionRange( caret, caret );
        events.changed();
    }

    function onKeyDown( field, event )
    {
        if ( event.isComposing )
            return;

        if ( event.key === 'Enter' && !event.shiftKey )
        {
            event.preventDefault();
            events.submit();

            return;
        }

        const index = fields.indexOf( field );
        const { selectionStart, selectionEnd } = field.area;
        const collapsed = selectionStart === selectionEnd && !event.shiftKey && !event.ctrlKey && !event.metaKey && !event.altKey;

        if ( !collapsed )
            return;

        const atStart = selectionStart === 0;
        const atEnd = selectionEnd === field.text.length;

        if ( atStart && event.key === 'Backspace' && field.kind !== 'typed' )
        {
            if ( field.text.length === 0 )
            {
                event.preventDefault();
                removeBlock( field );
            }
        }
        else if ( atStart && index > 0 && [ 'ArrowUp', 'ArrowLeft', 'Backspace' ].includes( event.key ) )
        {
            event.preventDefault();
            enter( fields[ index - 1 ], true );
        }
        else if ( atEnd && index + 1 < fields.length && [ 'ArrowDown', 'ArrowRight' ].includes( event.key ) )
        {
            event.preventDefault();
            enter( fields[ index + 1 ], false );
        }
    }

    function enter( field, atEnd )
    {
        const caret = atEnd ? field.text.length : 0;

        field.area.focus();
        field.area.setSelectionRange( caret, caret );
    }

    // ---- What the bar asks of it ---------------------------------------------------------

    function pieces()
    {
        return tidyPieces( fields.flatMap( ( field ) => piecesOf( field.text, field.marks ) ) );
    }

    function typedText()
    {
        return textOfPieces( pieces().filter( ( piece ) => piece.source === 'typed' ) );
    }

    /** The line over the box for something hidden in what stands in the sentence; a block has its own. */
    function sentenceHiddenLine()
    {
        return hiddenLine( fields.filter( ( field ) => field.kind === 'typed' ).map( ( field ) => field.text ).join( ' ' ) );
    }

    function setTyped( text )
    {
        fields = [ typedField() ];
        show();
        setField( fields[ 0 ], text, marksOf( text, 'typed' ) );
    }

    function setPlaceholder( text )
    {
        placeholder = text;
        applyState();
    }

    function setDisabled( value )
    {
        disabled = value;
        applyState();
    }

    function focus()
    {
        const active = fields.find( ( field ) => field.area === document.activeElement );

        if ( active === undefined )
            enter( fields.at( -1 ), true );
    }

    setTyped( '' );

    return { pieces, typedText, sentenceHiddenLine, setTyped, setPlaceholder, setDisabled, focus, isDisabled: () => disabled };
}
