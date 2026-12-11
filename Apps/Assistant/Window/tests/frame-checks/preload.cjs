// The checks' page reports to the checks' main process, as the window's page reaches its own.

const { contextBridge, ipcRenderer } = require( 'electron' );

contextBridge.exposeInMainWorld( 'frameChecks', {
    onStart: ( callback ) => ipcRenderer.on( 'frame-checks.start', ( event, ports ) => callback( ports ) ),
    finished: ( page ) => ipcRenderer.send( 'frame-checks.finished', page )
} );
