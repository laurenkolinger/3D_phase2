"""
Module: preview.py
Purpose: The 8-bit preview picture of one survey's orthomosaic, cropped to the
    model: the bounding box of the pixels the alpha channel marks valid (so
    no empty frame surrounds the survey), the 16-bit to 8-bit conversion of
    the colour samples, and the world file of the cropped picture. Pure
    Python 3.9 working on bytes by slicing, so it runs inside Metashape on
    the raw samples of a Metashape.Image (Image.tostring()) and in the tests.
Inputs: raw interleaved samples in the machine's byte order, the image size,
    its channel names ("RGBA"), its data type ("U16" or "U8"), and the
    world file values of the exported picture.
Outputs: a Box, the cropped red, green and blue bytes, and six world-file
    values.

The conversion keeps each 16-bit sample's high byte, v >> 8: 0 stays 0,
65535 becomes 255, and an 8-bit value v the frames carried as v * 257 (the
full-range scaling a 16-bit export of 8-bit video uses) comes back as v
exactly. Nothing is clamped, so no sample wraps or saturates.
"""
from __future__ import annotations

import sys
from dataclasses import dataclass

SAMPLE_BYTES = {"U8": 1, "U16": 2}
COLOUR_NAMES = "RGB"
ALPHA_NAME = "A"
RGB_CHANNELS = 3
NUL = b"\0"
LITTLE_ENDIAN = "little"


class PreviewError(ValueError):
    """A preview picture that cannot be made, with the reason."""


@dataclass(frozen=True)
class Box:
    """A pixel rectangle; right and bottom are exclusive."""

    left: int
    top: int
    right: int
    bottom: int

    @property
    def width(self) -> int:
        """Columns in the box."""
        return self.right - self.left

    @property
    def height(self) -> int:
        """Rows in the box."""
        return self.bottom - self.top


def _layout(raw: bytes, width: int, height: int, channels: str, data_type: str) -> tuple:
    """(bytes per sample, {channel name: index}) after checking the buffer against its description.

    Raises:
        PreviewError: for a data type other than U8 or U16, a channel string
            without R, G, B and A, a size that is not positive, or a buffer
            whose length does not match.
    """
    if data_type not in SAMPLE_BYTES:
        raise PreviewError(f"the preview export holds {data_type!r} samples; only U8 and U16 convert to 8 bits")
    names = {name: index for index, name in enumerate(channels or "")}
    missing = [name for name in COLOUR_NAMES + ALPHA_NAME if name not in names]
    if missing:
        raise PreviewError(f"the preview export has channels {channels!r}, without {', '.join(missing)}")
    for what, value in (("width", width), ("height", height)):
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise PreviewError(f"the preview export's {what} must be a whole number above zero, got {value!r}")
    expected = width * height * len(channels) * SAMPLE_BYTES[data_type]
    if len(raw) != expected:
        raise PreviewError(f"the preview export holds {len(raw)} bytes; {width} by {height} {channels} "
                           f"{data_type} needs {expected}")
    return SAMPLE_BYTES[data_type], names


def high_bytes(raw: bytes, bytes_per_sample: int, byteorder: str = sys.byteorder) -> bytes:
    """Every sample as 8 bits: an 8-bit sample as it is, a 16-bit sample's high byte (v >> 8).

    Parameters:
        raw: interleaved samples.
        bytes_per_sample: 1 or 2.
        byteorder: "little" or "big", the order the 16-bit samples are in.

    Raises:
        PreviewError: for any other sample width or byte order.

    Example:
        >>> list(high_bytes(bytes([0x00, 0x00, 0xFF, 0xFF, 0x01, 0x80]), 2, "little"))
        [0, 255, 128]
    """
    if bytes_per_sample == 1:
        return bytes(raw)
    if bytes_per_sample != 2 or byteorder not in (LITTLE_ENDIAN, "big"):
        raise PreviewError(f"cannot read {bytes_per_sample}-byte samples in {byteorder!r} byte order")
    return bytes(raw[1::2]) if byteorder == LITTLE_ENDIAN else bytes(raw[0::2])


def _first_set(row: bytes) -> int:
    """Index of the first non-zero byte, or len(row) when every byte is zero."""
    return len(row) - len(row.lstrip(NUL))


def _last_set(row: bytes) -> int:
    """Index of the last non-zero byte, or -1 when every byte is zero."""
    return len(row.rstrip(NUL)) - 1


def valid_box(raw: bytes, width: int, height: int, channels: str, data_type: str) -> Box | None:
    """The bounding box of the pixels whose alpha sample is not zero, or None when there is none.

    Every byte of the alpha sample counts, so a 16-bit alpha of 1 is valid
    as surely as one of 65535, in either byte order.

    Raises:
        PreviewError: when the buffer does not match its description (_layout).
    """
    size, names = _layout(raw, width, height, channels, data_type)
    step, offset = len(channels) * size, names[ALPHA_NAME] * size
    alpha_planes = [raw[offset + k::step] for k in range(size)]   # one byte per pixel each
    left, right, top, bottom = width, -1, None, None
    for y in range(height):
        rows = [plane[y * width:(y + 1) * width] for plane in alpha_planes]
        first = min(_first_set(row) for row in rows)
        if first == width:
            continue
        left = min(left, first)
        right = max(right, max(_last_set(row) for row in rows))
        top = y if top is None else top
        bottom = y
    if top is None:
        return None
    return Box(left=left, top=top, right=right + 1, bottom=bottom + 1)


def rgb8_crop(raw: bytes, width: int, height: int, channels: str, data_type: str, box: Box,
              byteorder: str = sys.byteorder) -> bytes:
    """The red, green and blue samples inside `box` as 8-bit, row by row, three bytes per pixel.

    Raises:
        PreviewError: when the buffer does not match its description, or the
            box is empty or reaches outside the image.
    """
    size, names = _layout(raw, width, height, channels, data_type)
    if not (0 <= box.left < box.right <= width and 0 <= box.top < box.bottom <= height):
        raise PreviewError(f"the crop {box} does not fit a {width} by {height} picture")
    eight = high_bytes(raw, size, byteorder)
    count = len(channels)
    out = bytearray(box.width * box.height * RGB_CHANNELS)
    row_bytes = box.width * RGB_CHANNELS
    for row_index, y in enumerate(range(box.top, box.bottom)):
        line = eight[(y * width + box.left) * count:(y * width + box.right) * count]
        start = row_index * row_bytes
        for position, name in enumerate(COLOUR_NAMES):
            out[start + position:start + row_bytes:RGB_CHANNELS] = line[names[name]::count]
    return bytes(out)


def cropped_world(tfw, box: Box) -> tuple:
    """The world file values of the picture cut to `box` from a picture placed by `tfw`.

    Only the top-left pixel's centre moves: by box.left pixels of width A
    and box.top pixels of height E.

    Example:
        >>> cropped_world((0.5, 0.0, 0.0, -0.5, 10.25, 20.75), Box(2, 1, 4, 2))
        (0.5, 0.0, 0.0, -0.5, 11.25, 20.25)
    """
    a, d, b, e, c, f = (float(v) for v in tfw)
    return (a, d, b, e, c + box.left * a, f + box.top * e)


def preview_resolution(native_m: float, width_px: int, height_px: int, max_side_px: int) -> float:
    """The pixel size, in metres, at which the orthomosaic's longest side fits `max_side_px`.

    Never finer than the native pixel size, so a small survey keeps its own
    pixels instead of being blown up.

    Raises:
        PreviewError: for a pixel size or a size that is not positive.

    Example:
        >>> preview_resolution(0.001, 4096, 1000, 2048)
        0.002
    """
    for what, value in (("pixel size", native_m), ("width", width_px), ("height", height_px),
                        ("longest preview side", max_side_px)):
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not value > 0:
            raise PreviewError(f"the preview's {what} must be a number above zero, got {value!r}")
    return max(float(native_m), max(width_px, height_px) * float(native_m) / max_side_px)


def world_file_text(values) -> str:
    """Six world-file values as the text of a .jgw or .tfw, one exact decimal per line."""
    return "\n".join(repr(float(v)) for v in values) + "\n"
