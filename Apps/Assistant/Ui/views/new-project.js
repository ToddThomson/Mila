// The sheet that makes a project (AssistantInterface.md 4.1, until phase 6): a name, what it is for, its folder and
// Create. The session makes it, with a new folder named for it unless the person chose one, and the page opens it.

import { element, button, clear } from '../dom.js';

const proposedWords = 'A new folder named for the project, in Mila in your Documents folder';

export function createNewProjectView( dialog, actions )
{
    const name = element( 'input', 'sheet-input' );
    const purpose = element( 'textarea', 'sheet-input sheet-purpose' );
    const create = button( 'setup-button primary', 'Create', 'project-create' );
    const where = element( 'div', 'sheet-folder-path' );

    // The folder the person chose in the picker, or null for the one Mila makes (AssistantProjects.md 2.1).
    let root = null;

    name.type = 'text';
    name.autocomplete = 'off';
    name.placeholder = 'Kyoto in November';
    name.setAttribute( 'aria-label', 'Name' );
    purpose.rows = 3;
    purpose.placeholder = 'What it is for, in a line or two. You can leave this for later.';
    purpose.setAttribute( 'aria-label', 'What it is for' );

    function canCreate()
    {
        return name.value.trim().length > 0;
    }

    function showRoot()
    {
        where.textContent = root ?? proposedWords;
        where.title = root ?? '';
    }

    function submit()
    {
        if ( !canCreate() )
            return;

        const request = { type: 'project.new', name: name.value.trim(), purpose: purpose.value.trim() };

        if ( root !== null )
            request.root = root;

        actions.send( request );
        dialog.close();
    }

    function onClick( event )
    {
        if ( event.target === dialog || event.target.closest( '[data-action="project-cancel"]' ) !== null )
        {
            dialog.close();

            return;
        }

        if ( event.target.closest( '[data-action="project-choose-folder"]' ) !== null )
            actions.chooseSheetFolder();

        if ( event.target.closest( '[data-action="project-create"]' ) !== null )
            submit();
    }

    function onKeyDown( event )
    {
        if ( event.key === 'Enter' && event.target === name )
        {
            event.preventDefault();
            submit();
        }
    }

    name.addEventListener( 'input', () => { create.disabled = !canCreate(); } );
    dialog.addEventListener( 'click', onClick );
    dialog.addEventListener( 'keydown', onKeyDown );

    function open()
    {
        if ( dialog.open )
            return;

        const foot = element( 'div', 'license-foot' );
        const nameLabel = element( 'label', 'sheet-label', 'Name' );
        const purposeLabel = element( 'label', 'sheet-label', 'What it is for' );
        const folder = element( 'div', 'sheet-label sheet-folder' );
        const folderRow = element( 'div', 'sheet-folder-row' );

        name.value = '';
        purpose.value = '';
        root = null;
        showRoot();
        create.disabled = true;
        nameLabel.append( name );
        purposeLabel.append( purpose );
        folderRow.append( where, button( 'setup-button', 'Choose…', 'project-choose-folder' ) );
        folder.append( element( 'span', null, 'Folder' ), folderRow );
        foot.append( button( 'setup-button', 'Cancel', 'project-cancel' ), create );

        clear( dialog );
        dialog.append( element( 'h2', 'license-title', 'New project' ), nameLabel, purposeLabel, folder, foot );
        dialog.showModal();
        name.focus();
    }

    /** The picker's answer while the sheet is open; a sheet closed meanwhile keeps nothing. */
    function chooseRoot( path )
    {
        if ( !dialog.open )
            return;

        root = path;
        showRoot();
    }

    return { open, chooseRoot, isOpen: () => dialog.open };
}
