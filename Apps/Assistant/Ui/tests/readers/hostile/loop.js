// A reader that never returns, for the reader checks: its frame is stopped and the page stays responsive.
defineReader( { name: 'loop', version: 1, read() { for ( ;; ) {} } } );
