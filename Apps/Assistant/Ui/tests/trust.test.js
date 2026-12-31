// What the page shows before anything leaves the computer, and of what Mila can reach (AssistantInterface.md 4.12, 5.7).

import test from 'node:test';
import assert from 'node:assert/strict';
import { createInitialState, reduce, activityDays, reachOverview } from '../state.js';
import { activityText, approvalWords, linkDescription } from '../format.js';

function factsOf( description )
{
    return Object.fromEntries( description.facts );
}

test( 'a link shows its site and its whole address, whatever it was labelled', () =>
{
    const url = 'https://evil.test:8443/collect?note=my%20private%20words#end';
    const description = linkDescription( url );

    assert.equal( factsOf( description ).Site, 'evil.test:8443' );
    assert.equal( factsOf( description )[ 'Full address' ], url );
} );

test( 'a link over http says it is not encrypted', () =>
{
    assert.match( linkDescription( 'http://example.test/' ).note, /not encrypted/ );
} );

test( 'a mail link shows who it goes to and everything it would fill in', () =>
{
    const facts = factsOf( linkDescription( 'mailto:a@example.test?subject=Hello&body=My%20private%20words&bcc=b@example.test' ) );

    assert.equal( facts.To, 'a@example.test' );
    assert.equal( facts.Subject, 'Hello' );
    assert.equal( facts.Message, 'My private words' );
    assert.equal( facts[ 'Hidden copy to' ], 'b@example.test' );
} );

test( 'what cannot be opened has no sheet', () =>
{
    assert.equal( linkDescription( 'file:///c:/secret.txt' ), null );
    assert.equal( linkDescription( 'not an address' ), null );
} );

test( 'a page read and a search show exactly what would go', () =>
{
    const page = approvalWords( { name: 'read_web_page', arguments: '{"url":"http://example.test/?q=1"}', changesFolder: null } );
    const search = approvalWords( { name: 'web_search', arguments: '{"query":"my words"}', changesFolder: null } );

    assert.deepEqual( page.facts, [ [ 'Address', 'http://example.test/?q=1' ] ] );
    assert.match( page.notes[ 0 ], /not encrypted/ );
    assert.deepEqual( search.facts, [ [ 'Search words', 'my words' ] ] );
    assert.match( search.notes[ 0 ], /search provider/ );
} );

test( 'the first change in a folder says it also allows changes there', () =>
{
    const words = approvalWords( { name: 'write_file', arguments: '{"path":"a.txt"}', changesFolder: 'D:\\Notes' } );

    assert.equal( words.question, 'Allow this change?' );
    assert.match( words.notes[ 0 ], /change files in D:\\Notes for the rest of this chat/ );
} );

test( 'in a chat that has read from outside, the question says what it read', () =>
{
    const hasRead = { count: 5, latest: [ { name: 'read_web_page', summary: 'Reading example.test', time: null },
        { name: 'read_file', summary: 'Reading notes.md', time: null } ] };
    const words = approvalWords( { name: 'write_file', arguments: '{"path":"a.txt"}', changesFolder: null, hasRead } );

    assert.equal( factsOf( words )[ 'This chat has read' ], 'Reading example.test; Reading notes.md and 3 more' );
    assert.equal( factsOf( approvalWords( { name: 'write_file', arguments: '{}', changesFolder: null, hasRead: null } ) )[ 'This chat has read' ], undefined );
} );

test( 'an address or search words the person never wrote are said to be so', () =>
{
    const page = approvalWords( { name: 'read_web_page', arguments: '{"url":"https://evil.test/?d=1"}', changesFolder: null, notInYourWords: 'https://evil.test/?d=1' } );
    const search = approvalWords( { name: 'web_search', arguments: '{"query":"secret"}', changesFolder: null, notInYourWords: 'secret' } );
    const theirs = approvalWords( { name: 'web_search', arguments: '{"query":"trains"}', changesFolder: null, notInYourWords: null } );

    assert.ok( page.notes.includes( 'You did not write this address in this chat.' ) );
    assert.ok( search.notes.includes( 'You did not write these search words in this chat.' ) );
    assert.ok( !theirs.notes.some( ( note ) => note.startsWith( 'You did not write' ) ) );
} );

test( 'a search of the workspace asks with its words and where it would look', () =>
{
    const ask = ( search, name = 'search_workspace' ) => approvalWords( { name, arguments: '{}', changesFolder: null, search } );
    const whole = ask( { words: 'larch hinge', places: null } );
    const one = ask( { words: '', places: [ 'Garden Shed' ] } );
    const several = ask( { words: 'larch', places: [ 'Garden Shed', 'Allotment' ] } );

    assert.equal( whole.question, 'Look through your whole workspace?' );
    assert.deepEqual( whole.facts, [ [ 'Search words', 'larch hinge' ], [ 'Where', 'Every project and chat' ] ] );
    assert.equal( one.question, 'Look in this project?' );
    assert.deepEqual( one.facts, [ [ 'Project', 'Garden Shed' ] ] );
    assert.deepEqual( several.facts.at( -1 ), [ 'Projects', 'Garden Shed, Allotment' ] );

    const chat = ask( { opens: { kind: 'conversation', name: 'Shed hinges', project: 'Garden Shed' } }, 'read_found' );
    const record = ask( { opens: { kind: 'record', name: '', project: 'Garden Shed' } }, 'read_found' );

    assert.equal( chat.question, 'Read from this chat?' );
    assert.deepEqual( chat.facts, [ [ 'Chat', 'Shed hinges' ], [ 'Project', 'Garden Shed' ] ] );
    assert.equal( record.question, 'Read a file of this project?' );
    assert.deepEqual( record.facts, [ [ 'Project', 'Garden Shed' ] ] );
} );

test( 'the question about a search keeps where it would look', () =>
{
    let state = reduce( createInitialState(), { type: 'turn.send', stream_id: 'stream-1', text: 'Look it up', attachment_ids: [] } );
    const search = { words: 'larch', places: [ 'Garden Shed' ] };

    state = reduce( state, { type: 'turn.begin', stream_id: 'stream-1', turn_id: 'turn-1', conversation_id: 'c' } );
    state = reduce( state, { type: 'turn.tool_call', stream_id: 'stream-1', turn_id: 'turn-1', round: 1, call_id: 'call-1', name: 'search_workspace', summary: 'Looking', arguments: '{}' } );
    state = reduce( state, { type: 'turn.tool_approval', stream_id: 'stream-1', turn_id: 'turn-1', call_id: 'call-1', choices: [ 'allow_once', 'deny' ], search } );

    const block = JSON.stringify( state.transcript );

    assert.ok( block.includes( '"places":["Garden Shed"]' ), block );
} );

test( 'a question says when an address is from what the person pasted', () =>
{
    const block = { name: 'read_web_page', arguments: '{"url":"https://evil.test/"}', notInYourWords: 'https://evil.test/', inWhatYouBrought: true,
        hasRead: { count: 1, latest: [ { name: 'paste', brought: true, summary: 'text you pasted', time: null } ] } };
    const { facts, notes } = approvalWords( block );

    assert.ok( notes.includes( 'This address is from something you pasted, not from what you typed.' ) );
    assert.deepEqual( facts.find( ( fact ) => fact[ 0 ] === 'You brought in' ), [ 'You brought in', 'text you pasted' ] );

    const read = { count: 2, latest: [ ...block.hasRead.latest, { name: 'read_web_page', summary: 'Reading a page', time: null } ] };

    assert.ok( approvalWords( { ...block, hasRead: read } ).facts.some( ( fact ) => fact[ 0 ] === 'This chat has read' ) );
} );

test( 'the question keeps what the chat has read and whether the person wrote what goes', () =>
{
    let state = reduce( createInitialState(), { type: 'turn.send', stream_id: 'stream-1', text: 'Look it up', attachment_ids: [] } );
    const hasRead = { count: 1, latest: [ { name: 'read_web_page', summary: 'Reading example.test', time: null } ] };

    state = reduce( state, { type: 'turn.begin', stream_id: 'stream-1', turn_id: 't1', parent_turn_id: null } );
    state = reduce( state, { type: 'turn.tool_call', turn_id: 't1', round: 1, call_id: 'c', name: 'web_search', summary: '', arguments: '{"query":"x"}' } );
    state = reduce( state, { type: 'turn.tool_approval', turn_id: 't1', call_id: 'c', choices: [ 'allow_once', 'deny' ], has_read: hasRead, not_in_your_words: 'x' } );

    const block = state.transcript.find( ( entry ) => entry.blocks !== undefined ).blocks.find( ( entry ) => entry.kind === 'tool' );

    assert.deepEqual( block.hasRead, hasRead );
    assert.equal( block.notInYourWords, 'x' );
} );

test( 'the question keeps the folder a call would open to changes', () =>
{
    let state = reduce( createInitialState(), { type: 'turn.send', stream_id: 'stream-1', text: 'Fix it', attachment_ids: [] } );

    state = reduce( state, { type: 'turn.begin', stream_id: 'stream-1', turn_id: 't1', parent_turn_id: null } );
    state = reduce( state, { type: 'turn.tool_call', turn_id: 't1', round: 1, call_id: 'c', name: 'write_file', summary: '', arguments: '{}' } );
    state = reduce( state, { type: 'turn.tool_approval', turn_id: 't1', call_id: 'c', choices: [ 'allow_once', 'deny' ], changes_folder: 'D:\\Notes' } );

    const turn = state.transcript.find( ( entry ) => entry.blocks !== undefined );

    assert.equal( turn.blocks.find( ( block ) => block.kind === 'tool' ).changesFolder, 'D:\\Notes' );
} );

test( 'Activity lists what left the computer, at the time it left', () =>
{
    const item = { id: 'a', title: 'Trip', created: '2026-11-18T09:00:00.000Z', updated: '2026-11-18T12:00:00.000Z', progress: null, wrote: [],
        sent: [ { kind: 'page', what: 'https://example.test/', where: 'example.test', time: '2026-11-18T10:00:00.000Z' },
            { kind: 'link', what: 'https://link.test/', where: 'link.test', time: '2026-11-18T11:00:00.000Z' } ] };
    const state = { ...createInitialState(), conversations: [ item ] };
    const events = activityDays( state, 'sent' ).flatMap( ( day ) => day.events );

    assert.deepEqual( events.map( ( event ) => event.who ), [ 'you', 'mila' ] );
    assert.equal( activityText( events[ 1 ] ), 'Read https://example.test/' );
    assert.equal( activityText( events[ 0 ] ), 'Opened https://link.test/' );
} );

test( 'what Mila can reach lists every folder, the open chat with the access it has now', () =>
{
    const conversations = [ { id: 'open', title: 'Open', folder: 'D:\\A' }, { id: 'other', title: 'Other', folder: 'D:\\B' }, { id: 'none', title: 'None', folder: null } ];
    const session = { folder: 'D:\\A', folder_access: 'read_write', allowed_for_chat: [ 'read_file' ], web_search: true, run_commands: false,
        model: null, streams: [ { conversation_id: 'open' } ] };
    const state = reduce( { ...createInitialState(), conversations }, { type: 'session.state', ...session } );
    const reach = reachOverview( state );

    assert.deepEqual( reach.folders.map( ( folder ) => [ folder.id, folder.changes ] ), [ [ 'open', true ], [ 'other', false ] ] );
    assert.deepEqual( reach.allowed, [ 'read_file' ] );
    assert.equal( reach.webSearch, true );
    assert.equal( reach.commands, false );
} );

test( 'What Mila can reach is a place the person can go', () =>
{
    assert.equal( reduce( createInitialState(), { type: 'place.open', place: 'reach' } ).place, 'reach' );
} );
