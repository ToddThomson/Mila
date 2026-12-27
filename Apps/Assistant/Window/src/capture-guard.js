// Mila's own window is hidden from screen capture while a program with a window runs beside it, since such a program
// can read the screen and the chat is what it would most want to read (Apps/Assistant/AssistantWindowPrograms.md 6, the
// default, 2026-12-16). Hidden only meanwhile, because the person's own screenshots and screen shares show the window
// blank while it is.

/**
 * Follows the session's `program.window_opened` and `program.window_closed` and calls @p protect with true as the first
 * run opens and false once the last has closed. `ended()` is for a session gone, whose runs ended with it.
 */
export function createCaptureGuard( protect )
{
    const running = new Set();

    function apply( wasHidden )
    {
        const hidden = running.size > 0;

        if ( hidden !== wasHidden )
            protect( hidden );
    }

    function observe( message )
    {
        if ( message === null || typeof message !== 'object' || !Number.isInteger( message.run ) )
            return;

        const wasHidden = running.size > 0;

        if ( message.type === 'program.window_opened' )
            running.add( message.run );
        else if ( message.type === 'program.window_closed' )
            running.delete( message.run );
        else
            return;

        apply( wasHidden );
    }

    function ended()
    {
        const wasHidden = running.size > 0;

        running.clear();
        apply( wasHidden );
    }

    return { observe, ended, hidden: () => running.size > 0 };
}
