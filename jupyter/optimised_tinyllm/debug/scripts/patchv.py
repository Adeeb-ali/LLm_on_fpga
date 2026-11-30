import struct
def patch(buf, mi=2, col0=0):
    """layer-0 V weights -> selector: row r reads column col0+r with weight 1, all scales 1.0"""
    off = struct.unpack_from("<Q", buf, 128 + 32 * mi + 16)[0] + 64
    bits, rows, cols = struct.unpack_from("<III", buf, 128 + 32 * mi + 4)
    G = cols // 32; sb = (G + 3) // 4; bpr = sb + cols // 8
    for r in range(rows):
        base = off + r * bpr * 8
        for g in range(sb * 4):
            struct.pack_into("<H", buf, base + 2 * g, 0x3F80 if g < G else 0)
        cb = base + sb * 8
        for c in range(cols):
            buf[cb + c] = 1 if c == col0 + r else 0
    return bits, rows, cols, bpr
