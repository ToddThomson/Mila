// The mock's records of what make_project and move_to_project did, as the session keeps them (AssistantInterface.md 5.4
// and 6): each on the call that made it, and every one a chat holds, for its list item.

/** The call @p callId in a chat's messages, when it holds an offer. */
export function callWithOffer( messages, callId )
{
    for ( const message of messages )
    {
        for ( const call of Array.isArray( message.tool_calls ) ? message.tool_calls : [] )
        {
            if ( call.call_id === callId && call.offer )
                return call;
        }
    }

    return null;
}

/** Every offer in a chat, with the message and call it is kept on, oldest first. */
export function offersIn( messages )
{
    const offers = [];

    for ( const [ index, message ] of messages.entries() )
    {
        for ( const call of Array.isArray( message.tool_calls ) ? message.tool_calls : [] )
        {
            if ( call.offer )
                offers.push( { ...call.offer, message: index, call_id: call.call_id } );
        }
    }

    return offers;
}
