"""Draws the pictures ImageDecoder.cpp and ImageDetails.cpp open, and prints what HuggingFace's loader reads from each.

The loader is Pillow's open, exif_transpose and convert("RGB"), as transformers' load_image does. The hash is FNV-1a 64 of the
RGB bytes. Needs Pillow and pillow-heif. Run from this folder.
"""

import io
import struct
import zlib

import pillow_heif
from PIL import Image, ImageCms, ImageOps

pillow_heif.register_heif_opener()

WIDTH, HEIGHT = 97, 61

XMP = (b'<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">'
       b'<rdf:Description exif:GPSLatitude="PlantedPlace"/></rdf:RDF></x:xmpmeta>')


def drawn():
    picture = Image.new("RGB", (WIDTH, HEIGHT))
    picture.putdata([tuple((x * 3 + y * 5 + channel * 40 + ((x // 9 + y // 7) % 2) * 90) & 255 if channel < 2
                           else (255 - x * 2) & 255 for channel in range(3))
                     for y in range(HEIGHT) for x in range(WIDTH)])
    return picture


def details(orientation):
    exif = Image.Exif()
    exif[0x010F] = "PlantedCamera"
    exif[0x0132] = "2026:12:28 09:41:07"
    exif[0x0112] = orientation
    exif.get_ifd(0x8769)[0x927C] = b"PlantedNotes"
    place = exif.get_ifd(0x8825)
    place[1] = "N"
    place[2] = (49.0, 16.0, 58.5)
    return exif.tobytes()


def wide_profile():
    profile = bytearray(ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes())
    count = struct.unpack(">I", profile[128:132])[0]
    colorants = {b"rXYZ": (0.5151, 0.2412, -0.0011), b"gXYZ": (0.2919, 0.6922, 0.0419), b"bXYZ": (0.1572, 0.0666, 0.7841)}

    for index in range(count):
        tag, offset, _ = struct.unpack(">4sII", profile[132 + 12 * index:144 + 12 * index])

        if tag in colorants:
            profile[offset + 8:offset + 20] = struct.pack(">3i", *[round(value * 65536) for value in colorants[tag]])

    return bytes(profile)


def main():
    source = drawn()
    transparent = source.convert("RGBA")
    transparent.putalpha(Image.linear_gradient("L").resize(source.size))

    source.save("plain.png")
    source.save("wide-color.png", icc_profile=wide_profile())
    transparent.save("transparent.png")
    source.quantize(60).save("palette.png")
    source.save("plain.jpg", quality=90)
    source.save("progressive.jpg", quality=90, progressive=True)
    source.save("wide-color.jpg", quality=90, icc_profile=wide_profile())
    source.convert("L").save("grey.jpg", quality=90)
    source.convert("CMYK").save("print.jpg", quality=95)

    for orientation in range(2, 9):
        source.save(f"turn-{orientation}.jpg", quality=90, exif=details(orientation), xmp=XMP, comment=b"PlantedComment")

    source.save("photo.png", exif=details(6), xmp=XMP)
    source.save("photo.webp", quality=90, exif=details(6), xmp=XMP)
    source.save("photo.heic", quality=90, exif=details(6), xmp=XMP)

    # A phone writes its video after the picture's end.
    with open("photo.jpg", "wb") as file:
        encoded = io.BytesIO()
        source.save(encoded, "JPEG", quality=90, exif=details(6), xmp=XMP, comment=b"PlantedComment", icc_profile=wide_profile())
        file.write(encoded.getvalue() + b"PlantedVideo" * 8)

    def chunk(name, content):
        return struct.pack(">I", len(content)) + name + content + struct.pack(">I", zlib.crc32(name + content))

    # The other ways a PNG stores its colors: 4 bits each of 16, black and white alone, grey with transparency, and 16 bits
    # a color, whose lower 8 are not the upper 8.
    source.quantize(16).save("few-colors.png", bits=4)
    source.convert("1").save("black-white.png")
    Image.merge("LA", (source.convert("L"), Image.linear_gradient("L").resize(source.size))).save("grey-transparent.png")

    with open("deep.png", "wb") as file:
        row = WIDTH * 3
        stored = source.tobytes()
        rows = b"".join(b"\0" + b"".join(bytes((value, 77)) for value in stored[y * row:(y + 1) * row]) for y in range(HEIGHT))
        file.write(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", WIDTH, HEIGHT, 16, 2, 0, 0, 0))
                   + chunk(b"IDAT", zlib.compress(rows)) + chunk(b"IEND", b""))

    # What HuggingFace's loader reads from the three JPEGs that are not one another turned, for a decoder that is near it and
    # not equal to it.
    for name in ["plain", "grey", "print"]:
        Image.open(f"{name}.jpg").convert("RGB").save(f"{name}-jpg-read.png")

    # A header that says 40,000 x 40,000, and nothing behind it worth unpacking.
    with open("map.png", "wb") as file:
        file.write(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", 40000, 40000, 8, 2, 0, 0, 0))
                   + chunk(b"IDAT", zlib.compress(b"\0" * 64)) + chunk(b"IEND", b""))

    for name in ["plain.png", "wide-color.png", "transparent.png", "palette.png", "few-colors.png", "black-white.png",
                 "grey-transparent.png", "deep.png", "plain.jpg", "progressive.jpg", "wide-color.jpg",
                 "grey.jpg", "print.jpg", *[f"turn-{orientation}.jpg" for orientation in range(2, 9)], "photo.png", "photo.webp", "photo.jpg",
                 "photo.heic"]:
        read = ImageOps.exif_transpose(Image.open(name)).convert("RGB")
        value = 0xCBF29CE484222325

        for byte in read.tobytes():
            value = ((value ^ byte) * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF

        print(f'{{ "{name}", {read.width}, {read.height}, 0x{value:016X} }},')


if __name__ == "__main__":
    main()
