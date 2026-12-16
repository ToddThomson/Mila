// The line between a project's app and the chat under it, dragged to share the area (Todd, 2026-12-16): neither is
// squeezed out, and anything unreadable kept for it divides the area as at first.

import { test } from 'node:test';
import assert from 'node:assert/strict';
import { clampAppShare } from '../views/dock.js';

test( 'the app\'s share of the area stays within bounds that leave both it and the chat usable', () =>
{
    assert.equal( clampAppShare( 0.5 ), 0.5 );
    assert.equal( clampAppShare( 0.05 ), 0.2, 'the app keeps a fifth' );
    assert.equal( clampAppShare( 0.99 ), 0.85, 'the chat keeps room for its last lines' );
    assert.equal( clampAppShare( Number.NaN ), 0.6, 'nothing kept divides it as at first' );
} );
