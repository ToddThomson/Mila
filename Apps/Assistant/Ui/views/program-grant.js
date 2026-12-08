// The sheet before a project's program runs (AssistantProjects.md 4.6.1): the program Mila built is untrusted until the
// person grants that build, so they are warned every time a build is new. Only the session's own request opens it.

import { element, button, clear } from '../dom.js';
import { programGrantWords } from '../format.js';

export function createProgramGrantView( dialog, actions )
{
    let shown = null;

    function onClick( event )
    {
        if ( event.target === dialog || event.target.closest( '[data-action="program-grant-cancel"]' ) !== null )
        {
            dialog.close();

            return;
        }

        if ( event.target.closest( '[data-action="program-grant-confirm"]' ) !== null )
        {
            const asked = shown;

            dialog.close();
            actions.grantProgram( asked );
        }
    }

    dialog.addEventListener( 'click', onClick );

    function open( asked )
    {
        const words = programGrantWords( asked );

        if ( words === null )
            return;

        const facts = element( 'dl', 'link-facts' );
        const foot = element( 'div', 'license-foot' );

        for ( const [ label, value ] of words.facts )
            facts.append( element( 'dt', null, label ), element( 'dd', null, value ) );

        // Not now comes first, so it is what the sheet focuses as it opens.
        foot.append( button( 'setup-button', 'Not now', 'program-grant-cancel' ), button( 'setup-button primary', words.action, 'program-grant-confirm' ) );

        shown = asked;
        clear( dialog );
        dialog.append( element( 'h2', 'license-title', words.title ), element( 'p', 'program-grant-warning', words.warning ), facts,
            element( 'p', 'link-note', words.note ), foot );
        dialog.showModal();
    }

    return { open, isOpen: () => dialog.open };
}
