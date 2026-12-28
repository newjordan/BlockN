"""Thirty-three intercolumniations, with a full-length tōshiya lane. Y up, metres."""
import numpy as np

from core.architectural_geometry import extrude_profile
from .kigumi import block, splice, tokyo, wedged_bent

AXES = np.linspace(-59.4, 59.4, 34)


def frame(x):
    for role, mesh in wedged_bent(4, 0, 1.2, 8.8):
        mesh.vertices[:] = mesh.vertices[:, [2, 1, 0]]*[-1, 1, 1]+[x, 0, 0]
        yield role, mesh
    yield 'king', block(x-.18, x+.18, 8.41, 10.8, -.18, .18)
    for s in (-1, 1):
        z = 8*s
        yield 'column', block(x-.2, x+.2, 1.2, 6, z-.2, z+.2)
        for role, arm in tokyo(x, 6, z, s):
            if role == "hijiki" and abs(x) > 59:
                arm.vertices[:, 0] = x + (arm.vertices[:, 0]-x)*3
            yield role, arm
        yield 'aisletie', block(x-.16, x+.16, 5.5, 5.86, *sorted((4.2*s, 7.8*s)))
        for d in (4, 8):
            yield 'shoe', block(x-.32, x+.32, 0, .72, s*d-.32, s*d+.32)


def roof():
    # Every sloping blade has two horizontal birdsmouths; the inner end
    # also takes a half seat on the shared ridge purlin.
    profile = [(0,11.2), (.2,11.2), (.2,11.1), (3.8,9.3), (3.8,9.2),
               (4.2,9.2), (4.2,9.1), (8.12,7.14), (8.12,7.04),
               (8.52,7.04), (8.52,6.94), (12,5.2), (12,5.58), (0,11.58)]
    blade = extrude_profile(profile, .16)
    yield 'ridge', block(-61.2, 61.2, 11.74, 12.17, -.18, .18)
    for s in (-1, 1):
        for x in np.linspace(-60.9, 60.9, 204):
            m = blade.copy()
            m.vertices[:] = m.vertices[:, [2, 1, 0]]*[-s, 1, s]+[x, 0, 0]
            yield 'taruki', m
        for i in range(272):
            x = -61.2+i*.45
            for j in range(12):
                tile = block(x, x+.45, 11.58, 11.74, *sorted((s*j, s*(j+1))))
                tile.vertices[:, 1] -= .5*abs(tile.vertices[:, 2])
                yield 'kawara', tile
        yield 'fascia', block(-61.2, 61.2, 5.18, 5.74, *sorted((12*s, 12.14*s)))
        gable = extrude_profile([(-7.8,7.04), (7.8,7.04), (0,10.4)], .14)
        gable.vertices[:] = gable.vertices[:, [2,1,0]]*[-1,1,1]+[s*59.68,0,0]
        yield 'gable', gable
        yield 'barge', block(*sorted((59.61*s,59.84*s)),6.64,7.04,-8.12,8.12)


def members():
    yield 'plinth', block(-60, 60, 0, .72, -3.6, 3.6)
    for s in (-1, 1):
        for d in (6, 10):
            yield 'plinth', block(-60, 60, 0, .72, s*d-1.6, s*d+1.6)
    for x in AXES:
        yield from frame(x)
    for x in np.linspace(-59.4, 59.4, 166):
        yield 'joist', block(x-.14, x+.14, .72, 1.08, -11.6, 11.6)
    for i in range(58):
        z = -11.6+i*.4
        yield 'board', block(-60, 60, 1.08, 1.2, z, z+.4)
    for i in range(6):
        z = -14+i*.4
        yield 'approach', block(-1.6, 1.6, 0, .2*(i+1), z, z+.4)
    # Over the terminal frames the purlins project to the verge rafters.
    lines = [(-8.32,6.64), (-4,8.8), (0,10.8), (4,8.8), (8.32,6.64)]
    for s in (-1, 1):
        for z, y in lines:
            yield 'outlook', block(*sorted((59.4*s,61.2*s)), y,y+.4,z-.2,z+.2)
    for left, right in zip(AXES, AXES[1:]):
        x = (left+right)/2
        for z, y in lines:
            for role, m in splice(1.8, y, z):
                yield role, m.apply_translation([x,0,0])
        for s in (-1, 1):
            z = s*8
            yield 'lintel', block(x-1.6, x+1.6, 4.5, 4.8, z-.15, z+.15)
            yield 'plaster', block(x-1.6, x+1.6, 4.8, 6, z-.06, z+.06)
            if s > 0 or abs(x)>4:
                yield 'paper', block(x-1.6, x+1.6, 1.2, 4.5, z-.03, z+.03)
                for u in np.linspace(x-1.5,x+1.5,16):
                    yield 'renji', block(u-.035,u+.035,1.2,4.5,z-.13,z-.03)
        # Tiered votive hall: 32 banks of 30 tablets and a central altar.
        if abs(x)<1:
            yield 'altar', block(-1.5,1.5,1.2,2.2,-1,2)
            continue
        for j in range(5):
            z = j*.72
            h = 1.6+j*.68
            yield 'dais', block(left,right,1.2,h,z,z+.72)
            for u in np.linspace(x-1.5,x+1.5,6):
                yield 'lotus', block(u-.24,u+.24,h,h+.14,z+.1,z+.62)
                yield 'gilt', block(u-.18,u+.18,h+.14,h+1.25,z+.26,z+.46)
                yield 'crest', block(u-.12,u+.12,h+1.25,h+1.37,z+.27,z+.45)
    yield from roof()
