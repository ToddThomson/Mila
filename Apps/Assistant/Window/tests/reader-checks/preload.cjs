// The readers' checks' page reports to the checks' main process, as the window's page reaches its own.

const { contextBridge, ipcRenderer } = require( 'electron' );

contextBridge.exposeInMainWorld( 'readerChecks', {
    onStart: ( callback ) => ipcRenderer.on( 'reader-checks.start', ( event, given ) => callback( given ) ),
    finished: ( outcome ) => ipcRenderer.send( 'reader-checks.finished', outcome )
} );
