"""Five-bay sanmon. Metres, Y up, pilgrimage axis along Z."""
import numpy as np
import trimesh

from core.architectural_geometry import extrude_profile
from .kigumi import block, mitesaki, sori, splice, wedged_bent

AXES = (-12.5, -7.5, -2.5, 2.5, 7.5, 12.5)


def frame(foot, head, upper):
    for x in AXES:
        for role, m in wedged_bent(2.5, 0, foot/2, head/2):
            m.vertices[:] = m.vertices[:, [2, 1, 0]]*[-2, 2, 2]+[x, 0, 0]
            yield role, m
        for sign in (-1, 1):
            yield from mitesaki(x, head, sign*5, sign)
    for z in (-6.8, -5, 5, 6.8):
        yield from splice(14.6, head+1.8, z, dovetail=upper)


def balcony():
    for x in np.linspace(-14.4, 14.4, 37):
        yield 'joist', block(x-.115, x+.115, 9.2, 9.5, -7.6, 7.6)
    for z in np.arange(-7.6, 7.59, .4):
        yield 'board', block(-14.6, 14.6, 9.5, 9.62, z, z+.4)
    for turn in range(4):
        width, depth = (14.4, 7.4) if turn%2 == 0 else (7.4, 14.4)
        def rail(role, l, r, b, t, w):
            m = block(l, r, b, t, depth-w, depth+w)
            for _ in range(turn):
                m.vertices[:, [0, 2]] = m.vertices[:, [2, 0]]*[-1, 1]
            return role, m
        for y in (9.82, 10.35, 10.76):
            end = width+(.09 if turn%2 == 0 else -.09)
            yield rail('rail', -end, end, y, y+.12, .09)
        for x in np.linspace(-width, width, round(width*5), endpoint=False):
            for b, t in ((9.62,9.82), (9.94,10.35), (10.47,10.76)):
                yield rail('baluster', x-.04, x+.04, b, t, .04)


def screens():
    for s in (-1, 1):
        for x in (-10, -5, 0, 5, 10):
            if abs(x) == 10:
                heights = [(0, 7), (9.62, 16)]
            elif x == 0:
                heights = [(13.6, 16)]
            else:
                heights = [(9.62, 16)]
            for b, t in heights:
                z = 5*s
                for y in (b, t-.3):
                    yield 'lintel', block(x-2.1, x+2.1, y, y+.3, z-.18, z+.18)
                for u in np.linspace(x-2, x+2, 19):
                    yield 'lattice', block(u-.061, u+.061, b+.3, t-.3, z-.1, z+.1)


def irimoya():
    # Hipped skirt meets a 20 m gabled upper roof at the break of pitch.
    yield from sori(16.8, 9.8, 6.8, 3.8, 18.38, rows=12)
    t = 3/6.8
    bearing = 18.2+3.8*(.48*t+.52*t*t)
    for z in (-6.8, 6.8):
        yield 'purlin', block(-13, 13, bearing-.3, bearing, z-.15, z+.15)
        for x in AXES:
            yield 'strut', block(x-.16, x+.16, 18.64, bearing-.3, z-.16, z+.16)
    for x in AXES:
        yield 'tie', block(x-.2, x+.2, 18.2, 18.64, -7, 7)
        if abs(x) < 10:
            yield 'strut', block(x-.16, x+.16, 18.64, 24.4, -.16, .16)
            for z in (-3, 3):
                yield 'strut', block(x-.16, x+.16, 18.64, 21.7, z-.16, z+.16)
    for z in (-3, 3):
        yield 'purlin', block(-10, 10, 21.7, 22, z-.15, z+.15)
    yield 'munagi', block(-10, 10, 24.4, 24.7, -.16, .16)
    for s in (-1, 1):
        m = extrude_profile([(-3,22), (3,22), (0,24.7)], .2)
        m.vertices[:] = m.vertices[:, [2,1,0]]*[-1,1,1]+[9.8*s,0,0]
        yield 'gable', m
        for i in range(50):
            x = -10+i*.4
            for j in range(6):
                z = j*.5 if s > 0 else -(j+1)*.5
                tile = block(x, x+.4, 24.88, 25.04, z, z+.5)
                tile.vertices[:, 1] -= .9*s*tile.vertices[:, 2]
                yield 'kawara', tile
            r = block(x+.14, x+.26, 24.7, 24.88, min(0,3*s), max(0,3*s))
            r.vertices[:, 1] -= .9*s*r.vertices[:, 2]
            yield 'taruki', r
    yield 'ridge', block(-10.45, 10.45, 25, 25.48, -.28, .28)


def members():
    for x in AXES:
        for z in (-5, 5):
            yield 'soseki', block(x-1, x+1, 0, .26, z-1, z+1)
            for b, h, radius in ((.26,.16,.96), (.42,.22,.79), (.64,.1,.86)):
                stone = trimesh.creation.cylinder(radius, h, sections=16)
                stone.vertices[:] = stone.vertices[:, [0,2,1]]*[1,1,-1]+[x,b+h/2,z]
                yield 'lotus', stone
    yield from frame(.74, 7, False)
    yield from balcony()
    yield from frame(9.62, 16, True)
    yield from screens()
    yield from irimoya()
