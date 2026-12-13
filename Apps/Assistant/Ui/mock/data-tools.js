// The mock's answers to a project's data tools (AssistantProjectApps.md 5, step 3b), over records held in memory in the
// shape the session's DataTools gives them, so an app drawn over the mock is drawn as it would be over a real project.

const toolNames = [ 'list_records', 'describe_record', 'read_record', 'search_records' ];

const startOf = ( record ) => ( typeof record.when?.start === 'string' ? record.when.start : '' );

function listed( record )
{
    return { id: record.id, original: record.original, kind: record.kind, title: record.title, when: record.when ?? null,
        summary: record.summary ?? {}, from_outside: record.from_outside === true };
}

function newestFirst( records )
{
    return [ ...records ].sort( ( left, right ) => ( startOf( right ).localeCompare( startOf( left ) ) || left.original.localeCompare( right.original ) ) );
}

const wordsOf = ( text ) => String( text ?? '' ).toLowerCase().split( /\s+/ ).filter( ( word ) => word.length > 0 );

/**
 * The answer to @p tool for @p project (`{name, records}`, each record listed fields and its `content`), as `{result}`
 * or `{problem}`; @p named are the tools the app's app.json names.
 */
export function answerDataTool( project, tool, args, named )
{
    if ( !toolNames.includes( tool ) )
        return { problem: tool + ' is not a tool Mila offers an app.' };

    if ( !named.includes( tool ) )
        return { problem: 'The app\'s app.json does not name ' + tool + ' in its tools.' };

    const records = newestFirst( project.records );
    const byId = ( id ) => records.find( ( record ) => record.id === id );

    if ( tool === 'list_records' )
    {
        const words = wordsOf( args.words );
        const limit = Math.min( Number.isInteger( args.limit ) && args.limit > 0 ? args.limit : 50, 1000 );
        const kept = records.filter( ( record ) => ( args.kind === undefined || record.kind === args.kind )
            && ( args.from === undefined || startOf( record ) >= args.from )
            && ( args.to === undefined || startOf( record ).slice( 0, args.to.length ) <= args.to )
            && words.every( ( word ) => ( record.title + ' ' + record.original ).toLowerCase().includes( word ) ) );

        return { result: { project: project.name, records: kept.slice( 0, limit ).map( listed ), more: Math.max( 0, kept.length - limit ) } };
    }

    const record = byId( args.id );

    if ( tool === 'describe_record' )
        return record === undefined ? { problem: 'There is no record ' + args.id + ' in this project.' } : { result: { project: project.name, ...listed( record ) } };

    if ( tool === 'read_record' )
        return record === undefined ? { problem: 'There is no record ' + args.id + ' in this project.' } : { result: { id: record.id, content: record.content ?? null } };

    const words = wordsOf( args.words );

    if ( words.length === 0 )
        return { problem: 'words names what to look for.' };

    const matches = records.filter( ( record ) => words.every( ( word ) => ( record.title + ' ' + record.original ).toLowerCase().includes( word ) ) )
        .map( ( record ) => ( { ...listed( record ), project: project.name, passage: record.title } ) );

    return { result: { matches, more: 0 } };
}
