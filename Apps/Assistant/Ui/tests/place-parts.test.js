// Headings in title case (Todd's review, 2026-12-10: "I prefer Titles and Headings to Use proper capitalization rules").

import { test } from 'node:test';
import assert from 'node:assert/strict';
import { titleCase } from '../views/place-parts.js';

test( 'a heading capitalizes every word but the small joining ones, which are capitalized only first', () =>
{
    assert.equal( titleCase( 'At a glance' ), 'At a Glance' );
    assert.equal( titleCase( 'Recent projects' ), 'Recent Projects' );
    assert.equal( titleCase( 'Recent chats' ), 'Recent Chats' );
    assert.equal( titleCase( 'Waiting for you' ), 'Waiting for You' );
    assert.equal( titleCase( 'What Mila can reach' ), 'What Mila Can Reach' );
    assert.equal( titleCase( 'The internet' ), 'The Internet' );
} );
