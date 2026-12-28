"""
Writes the character classes Mila's BPE split patterns use into Src/Data/Tokenizers/Implementation/UnicodeClass.cpp.

The classes are \\p{L}, \\p{N}, \\p{M} and \\s. They come from the Python that runs this, whose Unicode version has to be
the one asked for, and are then held to HuggingFace's `tokenizers` over every code point where that package is installed:
the ids a model was trained on came from its regex, so where the two disagree nothing is written.

Usage (Python 3.14 has Unicode 16.0):
    python Tools/Converters/unicode_classes.py
    python Tools/Converters/unicode_classes.py --check    # write nothing; fail if the file is out of date
"""

import argparse
import sys
import unicodedata
from pathlib import Path

UNICODE_VERSION = '16.0.0'
SOURCE = Path( __file__ ).resolve().parents[ 2 ] / 'Src' / 'Data' / 'Tokenizers' / 'Implementation' / 'UnicodeClass.cpp'
BEGIN = '            // <generated>\n'
END = '            // </generated>\n'
CLASSES = { 'L': r'\p{L}', 'N': r'\p{N}', 'M': r'\p{M}', 'S': r'\s' }

# White_Space, which is a property of its own and no general category.
WHITE_SPACE = { *range( 0x09, 0x0E ), 0x20, 0x85, 0xA0, 0x1680, *range( 0x2000, 0x200B ), 0x2028, 0x2029, 0x202F, 0x205F, 0x3000 }


def class_of( code_point: int ) -> str | None:
    if code_point in WHITE_SPACE:
        return 'S'

    major = unicodedata.category( chr( code_point ) )[ 0 ]

    return major if major in 'LNM' else None


def code_points():
    return ( c for c in range( 0x110000 ) if not 0xD800 <= c < 0xE000 )


def ranges() -> list[ tuple[ int, int, str ] ]:
    found: list[ tuple[ int, int, str ] ] = []

    for code_point in code_points():
        name = class_of( code_point )

        if name is None:
            continue

        if found and found[ -1 ][ 1 ] == code_point - 1 and found[ -1 ][ 2 ] == name:
            found[ -1 ] = ( found[ -1 ][ 0 ], code_point, name )
        else:
            found.append( ( code_point, code_point, name ) )

    return found


def disagreements() -> list[ str ] | None:
    """Code points HuggingFace's regex classes otherwise, or None when the package is not installed."""
    try:
        from tokenizers import Regex, normalizers
    except ImportError:
        return None

    problems = []

    for name, pattern in CLASSES.items():
        remove = normalizers.Replace( Regex( pattern ), '' )

        for block in range( 0, 0x110000, 0x1000 ):
            members = [ c for c in range( block, block + 0x1000 ) if not 0xD800 <= c < 0xE000 ]

            if not members:
                continue

            left = set( map( ord, remove.normalize_str( ''.join( map( chr, members ) ) ) ) )
            problems += [ f'U+{c:04X} {pattern}' for c in members if ( c not in left ) != ( class_of( c ) == name ) ]

    return problems


def main() -> int:
    parser = argparse.ArgumentParser( description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter )
    parser.add_argument( '--check', action='store_true' )
    arguments = parser.parse_args()

    if unicodedata.unidata_version != UNICODE_VERSION:
        print( f'This Python has Unicode {unicodedata.unidata_version}; {UNICODE_VERSION} is needed.', file=sys.stderr )
        return 1

    problems = disagreements()

    if problems:
        print( f'{len( problems )} code points HuggingFace classes otherwise: {problems[ :10 ]}', file=sys.stderr )
        return 1

    print( 'not compared with HuggingFace: tokenizers is not installed' if problems is None else 'every code point as HuggingFace classes it' )

    entries = [ f'{{ 0x{first:X}, 0x{last:X}, {name} }},' for first, last, name in ranges() ]
    rows = [ '            ' + ' '.join( entries[ i:i + 5 ] ) + '\n' for i in range( 0, len( entries ), 5 ) ]
    text = SOURCE.read_bytes().decode( 'utf-8' )
    newline = '\r\n' if '\r\n' in text else '\n'
    text = text.replace( '\r\n', '\n' )
    written = text[ :text.index( BEGIN ) + len( BEGIN ) ] + ''.join( rows ) + text[ text.index( END ): ]

    if arguments.check:
        print( 'up to date' if written == text else 'out of date' )
        return 0 if written == text else 1

    SOURCE.write_bytes( written.replace( '\n', newline ).encode( 'utf-8' ) )
    print( f'{len( entries )} ranges written to {SOURCE}' )

    return 0


if __name__ == '__main__':
    sys.exit( main() )
