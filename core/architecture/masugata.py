"""Two offset yagura-mon defend a dogleg from the canal town to the dai-tenshu."""
from . import jokamachi, renritsu
from .garan import place, slope
from .kigumi import block, wedged_bent


def moat_bridge():
    """Six four-metre spans. Each stringer breaks over the middle cap."""
    for z in range(-66, -41, 4):
        if z in (-66, -42):
            # End bearings stand just inside the moat.
            a, b = (-66, -65.5) if z == -66 else (-42.5, -42)
            yield 'abutment', block(-2.6, 2.6, -3.6, -.64, a, b)
        else:
            for x in (-1.8, 1.8):
                yield 'pad', block(x-.52, x+.52, -3.6, -3.2, z-.52, z+.52)
            yield from wedged_bent(1.8, z, -3.2, -1)
            yield 'capbeam', block(-2.6, 2.6, -1, -.64, z-.25, z+.25)
    for x in (-2, -1, 0, 1, 2):
        for z in (-66, -54):
            yield 'stringer', block(x-.15, x+.15, -.64, -.16, z, z+12)
    for i in range(80):
        z = -66+i*.3
        yield 'plank', block(-2.5, 2.5, -.16, 0, z, z+.3)
    for x in (-2.15, 2.15):
        for i in range(13):
            z = -65.9+i*23.8/12
            yield 'newel', block(x-.1, x+.1, 0, 1.1, z-.1, z+.1)
            if i < 12:
                yield 'rail', block(x-.06, x+.06, .46, .58, z+.1, z+23.8/12-.1)
        yield 'handrail', block(x-.13, x+.13, 1.1, 1.25, -66, -42)


def loopholes(length):
    """Tiled tsuiji fence with a framed firing slit in every panel."""
    bays = round(length/1.6)
    pitch = (length-.2)/bays
    yield 'sill', block(0, length, 0, .25, -.32, .32)
    for i in range(bays+1):
        x = i*pitch
        yield 'post', block(x, x+.2, .25, 3.4, -.15, .15)
        if i == bays:
            break
        c = x+.1+pitch/2
        for a,b,y,h in ((x+.2,x+pitch,.25,1.4), (x+.2,x+pitch,1.92,3.4),
                        (x+.2,c-.13,1.4,1.92), (c+.13,x+pitch,1.4,1.92)):
            yield 'plaster', block(a,b,y,h,-.12,.12)
    yield 'plate', block(0, length, 3.4, 3.6, -.2, .2)
    for i in range(bays*5):
        w = length/(bays*5)
        for z in (-.55, 0):
            yield slope('kawara', i*w, (i+1)*w, z, z+.55, lambda u,v: 3.68-.4*abs(v), .12)
    yield 'ridge', block(0, length, 3.8, 3.96, -.09, .09)


def forecourt():
    yield 'road', block(-21, 53, -4, 0, -42, 46)
    yield 'bed', block(-21, 53, -4, -3.6, -66, -42)
    yield 'water', block(-21, 53, -2.42, -2.4, -66, -42)
    yield from place(moat_bridge(), 16, 0)
    for x,z in ((16,-39), (0,-25)):
        yield from place(jokamachi.yaguramon(), x, z)
        for a,b in ((-8,x-3.42), (x+3.42,24)):
            yield from place(loopholes(b-a), a, z)
    for x in (-8.32, 24.32):
        yield from place(loopholes(14.64), x, -39.32, 1)


def members():
    yield from renritsu.members()
    yield from forecourt()
    yield from place(jokamachi.members(), 16, -104)
