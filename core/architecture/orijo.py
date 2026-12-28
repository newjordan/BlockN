"""Ori-jō: three ridge citadels and two double-leaf bascules. Y up, metres."""
from math import pi
from trimesh.transformations import rotation_matrix
from . import tenshukaku
from .garan import place, slope
from .kigumi import block, sori
from .tozan import ring
from .uto import bored


def journal():
    # Outer fixed bolster and inner revolving heel, both bushed to a square shaft.
    yield 'bolster', ring(3.1, 3.6, .20, True)
    yield 'bearing', ring(3.1, 3.6, .20)
    yield 'heel', ring(2.5, 3, .20, True)
    yield 'liner', ring(2.5, 3, .20)
    yield 'tenon', bored(2.5, 3.94, -.12, .12, -.12, .12, 3.76).apply_transform(
        rotation_matrix(-pi/2, [0, 1, 0]))
    yield 'washer', ring(3.6, 3.72, .29)
    yield 'cotter', block(-.38, .38, -.04, .04, 3.72, 3.8)


def moving():
    yield 'trunnion', block(-.12, .12, -.12, .12, -2.5, 2.5)
    for s in (-1, 1):
        z = s*2.75
        for role, mesh in place(journal(), 0, 0, 1-s):
            if role != 'bolster':
                yield role, mesh
        yield 'chord', block(-.32, 16, .32, .66, z-.25, z+.25)
        for i in range(8):
            x = 1.90*i+.16
            yield 'queen', block(x-.1, x+.1, .82, 2, z-.1, z+.1)
            yield slope('diagonal', x+.1, x+1.70, z-.08, z+.08,
                        lambda u,v: .82+1.02*(u-x-.1)/1.60, .16)
            for j in range(5):
                a = x+.32+j*.32
                yield 'spindle', block(a, a+.055, .82, 2, z+.13, z+.19)
        yield "queen", block(15.26, 15.46, .82, 2, z-.1, z+.1)
        yield 'parapet', block(0, 16, 2, 2.2, z-.2, z+.2)
    for i in range(64):
        yield 'plank', block(i/4, (i+1)/4, .66, .82, -3, 3)


def leaf(notch):
    # Index on the 48 facets of the journal: the mating bore stays congruent.
    if notch not in range(9):
        raise ValueError('heel stop exceeded')
    spin = rotation_matrix(notch*pi/24, [0, 0, 1])
    for role, mesh in moving():
        yield role, mesh.apply_transform(spin)
    for s in (-1, 1):
        z = 3.35*s
        yield 'bolster', ring(z-.25, z+.25, .20, True)
        yield 'corbel', block(-2, .52, -.9, -.32, z-.25, z+.25)
        yield 'knee', block(-2, -1.46, -2, -.9, z-.25, z+.25)
    if not notch:
        yield 'apronboard', block(-2, 0, .66, .82, -3, 3)
        for z in (-2.75, 2.75):
            yield 'apronbeam', block(-2, -.32, .32, .66, z-.25, z+.25)


def stockade(length):
    """Twin rails capture the slotted parapet between heavy uprights."""
    for j in range(length):
        yield "upright", block(j, j+.14, .82, 3.1, -.15, .15)
        for y in (1, 2.85):
            yield "rail", block(j+.14, j+1, y, y+.15, -.12, .12)
        for k in range(6):
            a = j+.14+k*.14
            if k==3:
                yield "pale", block(a, a+.14, 1.15, 2, -.07, .07)
                yield "pale", block(a, a+.14, 2.5, 2.85, -.07, .07)
            else:
                yield "pale", block(a, a+.14, 1.15, 2.85, -.07, .07)
    yield "upright", block(length, length+.14, .82, 3.1, -.15, .15)
    yield "coping", block(0, length+.14, 3.1, 3.28, -.22, .22)


def members(openings=(0, 6)):
    west, east = openings
    yield 'river', block(-104, 104, -23, -22, -17, 43)
    for x in (-76, 0, 76):
        for i in range(12):
            w = 20+(11-i)*.48
            yield 'crag', block(x-w, x+w, -22+i*1.8, -20.2+i*1.8, 16-w-3, 16+w+3)
        yield 'bailey', block(x-20, x+20, -.4, .82, -7, 39)
        for z in (-6.5, 38.5):
            yield from place(stockade(39), x-19.57, z)
        for side in (-19.5, 19.5):
            yield from place(stockade(33), x+side, 4.5, 1)
        scale = 1.23 if not x else 1
        for role, m in place(tenshukaku.members(), x, 21, scale=scale):
            yield role, m.apply_translation([0, .82, 0])
        for s in (-1, 1):
            if x*s > 0:
                continue
            g = x+15*s
            for a in (-2, 2):
                for z in (-4, 4):
                    yield 'gatepost', block(g+a-.28, g+a+.28, .82, 6, z-.28, z+.28)
                yield 'lintel', block(g+a-.32, g+a+.32, 6, 6.5, -5, 5)
            yield from place(sori(6, 4, 2, 2, 6.5), g, 0, 1)
    for center, notch in ((-38, west), (38, east)):
        for s in (-1, 1):
            yield from place(leaf(notch), center-16*s, 0, 1-s)
