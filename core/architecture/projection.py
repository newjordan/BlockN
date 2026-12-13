"""Small CPU rasterizer shared by section underlays and seed contact sheets."""
import struct
import zlib

import numpy as np


def png(rgb):
    """Unfiltered RGB scanlines, no optional imaging dependencies."""
    def chunk(label, data):
        return (struct.pack('>I', len(data)) + label + data +
                struct.pack('>I', zlib.crc32(label + data)))

    h, w, _ = rgb.shape
    payload = b''.join(b'\0' + row.tobytes() for row in rgb)
    return (b'\x89PNG\r\n\x1a\n' + chunk(b'IHDR', struct.pack('>IIBBBBB', w, h, 8, 2, 0, 0, 0)) +
            chunk(b'IDAT', zlib.compress(payload)) + chunk(b'IEND', b''))


def raster(points, w, h, *, clip=None):
    """Depth and winning triangle per pixel, in bounded batches of candidates."""
    low = np.ceil(points[:, :, :2].min(axis=1)).astype(int).clip(0, [w, h])
    high = (np.floor(points[:, :, :2].max(axis=1)).astype(int) + 1).clip(0, [w, h])
    shape = high - low
    counts = shape.prod(axis=1)
    prefix = counts.cumsum()
    z = np.full(h * w, -np.inf)
    owner = np.full(h * w, -1, dtype=int)
    # Flat candidate offsets bound memory even for a full-frame triangle.
    total = prefix[-1] if len(prefix) else 0
    batch = 250_000
    for start in range(0, total, batch):
        offsets = np.arange(start, min(start + batch, total))
        ids = prefix.searchsorted(offsets, side='right')
        offset = offsets - (prefix[ids] - counts[ids])
        x = low[ids, 0] + offset % shape[ids, 0]
        y = low[ids, 1] + offset // shape[ids, 0]
        a = points[ids, 0]
        b = points[ids, 1] - a
        c = points[ids, 2] - a
        dx, dy = x - a[:, 0], y - a[:, 1]
        det = b[:, 0] * c[:, 1] - b[:, 1] * c[:, 0]
        with np.errstate(invalid='ignore', divide='ignore'):
            u = (dx * c[:, 1] - dy * c[:, 0]) / det
            v = (dy * b[:, 0] - dx * b[:, 1]) / det
        inside = (u >= -1e-8) & (v >= -1e-8) & (u + v <= 1.00000001)
        pix = (x + y * w)[inside]
        depth = a[inside, 2] + u[inside] * b[inside, 2] + v[inside] * c[inside, 2]
        candidates = ids[inside]
        if clip is not None:
            keep = depth <= clip
            pix, depth, candidates = pix[keep], depth[keep], candidates[keep]
        np.maximum.at(z, pix, depth)
        wins = depth == z[pix]
        owner[pix[wins]] = candidates[wins]
    return z.reshape(h, w), owner.reshape(h, w)
