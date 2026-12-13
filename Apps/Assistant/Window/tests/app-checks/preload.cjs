// The app checks' checks' page reports to the checks' main process, as the window's page reaches its own.

const { contextBridge, ipcRenderer } = require( 'electron' );

contextBridge.exposeInMainWorld( 'appChecks', {
    onStart: ( callback ) => ipcRenderer.on( 'app-checks.start', () => callback() ),
    finished: ( outcome ) => ipcRenderer.send( 'app-checks.finished', outcome )
} );
