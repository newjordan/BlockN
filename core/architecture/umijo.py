"""Island water bailey. A tipping patrol walk clears the tidal channel (Y up, m)."""
from math import radians
import numpy as np
import trimesh
from .kigumi import block
from .renritsu import placed, turret, watari
from .himeji_precinct import crest
from .tenshukaku import walls


def journal(z, width, radius):
    """Square oak housing bored along Z; corner rays terminate on both flats."""
    m = trimesh.creation.annulus(radius, .45, width, sections=48)
    xy = m.vertices[:, :2]
    mask = np.linalg.norm(xy, axis=1) > .4
    xy[mask] *= .45 / abs(xy[mask]).max(1)[:, None]
    return m.apply_translation([0, 0, z])


def leaf():
    yield 'trunnion', trimesh.creation.cylinder(.24, 5.8, sections=48)
    yield 'heel', block(-.5,.45,.45,.5,-2.1,2.1)
    for z in (-1.8, -.6, .6, 1.8):
        yield 'boss', journal(z, .36, .24)
        yield 'rib', block(.45, 12, -.32, .32, z-.18, z+.18)
    for i in range(42):
        x = .45 + i*.275
        yield 'plank', block(x, x+.275, .32, .5, -2.1, 2.1)
    for z in (-2, 2):
        yield 'curb', block(.45, 12, .5, .67, z-.1, z+.1)


def drawbridge(angle):
    """Closed at zero. The shaft turns with the ribs in two fixed liners."""
    if not 0 <= angle <= 85:
        raise ValueError('bridge travel')
    turn = trimesh.transformations.rotation_matrix(radians(angle), [0,0,1])
    for role,m in leaf():
        yield role,m.apply_transform(turn)
    for z in (-2.5, 2.5):
        yield 'liner', trimesh.creation.annulus(.242,.31,.6,sections=48).apply_translation([0,0,z])
        yield 'housing', journal(z,.6,.31)
        yield 'bolster', block(-.75,.55,-.85,-.45,z-.4,z+.4)
        yield 'pile', block(-.32,.32,-6.5,-.85,z-.32,z+.32)
        for x in (-.49,.49):
            yield 'dog', block(x-.04,x+.04,-.45,.55,z-.23,z+.23)
        yield 'strap', block(-.45,.45,.45,.55,z-.23,z+.23)
    yield 'landing', block(11.5,12.1,-.75,-.32,-2.2,2.2)
    for z in (-1.8,1.8):
        yield 'pile', block(11.5,12.1,-6.5,-.75,z-.3,z+.3)


def wharf(side):
    a,b = (6.1,19) if side>0 else (-19,-6.75)
    for i in range(24):
        z = -16+i*.25
        yield 'board',block(a,b,6.88,7,z,z+.25)
    for x in np.linspace(a+.18,b-.18,15):
        yield 'joist',block(x-.18,x+.18,6.5,6.88,-16,-10)
    for z in (-15.65,-13,-10.35):
        yield 'sill',block(a,b,6,6.5,z-.26,z+.26)
        for x in np.linspace(a+1.4,b-1.4,6):
            yield 'pile',block(x-.24,x+.24,0,6,z-.24,z+.24)
    for i in range(16):
        x = side*16-2+.25*i
        yield 'board',block(x,x+.25,6.88,7,-10,-6.2)
    for x in (side*16-1.7,side*16,side*16+1.7):
        yield 'sill',block(x-.2,x+.2,6.5,6.88,-10,-6.2)


def watergate():
    # Carry both fighting floors on four stepped cantilever fans per bank.
    for role,m in watari(19.6):
        if role!='ishi':
            yield role,m.apply_translation([-9.8,0,0])
    for s in (-1,1):
        for z in (-1.95,-.65,.65,1.95):
            for i in range(4):
                x = 9.8-i*1.15
                y = 4.6+i*.4
                yield 'outrigger',block(*sorted((s*x,s*14)),y,y+.4,z-.23,z+.23)
            if s == 1:
                yield 'span',block(-9.8,9.8,6.2,6.6,z-.23,z+.23)
    for x in (-16,16):
        yield from placed(crest(-7.7,22.78,False),x,0)


def members(angle=32):
    yield 'tide',block(-29,29,-.5,0,-25,45)
    for s in (-1,1):
        # Open a third portal onto the wharf at the foot of each sea tower.
        for role,m in placed(turret(s,False,4),s*16,0):
            if role in ('plaster','lintel','renji','sill') and m.bounds[1,1] < 11:
                continue
            yield role,m
        yield from placed(walls(6,6,7,1,(0,2,3 if s==1 else 1)),s*16,0)
        yield from placed(turret(s,True,3),s*16,32)
        yield from placed(watari(19.6),s*16,6.2,True)
        yield from wharf(s)
    yield from placed(watari(19.6),-9.8,32)
    yield from watergate()
    for role,m in drawbridge(angle):
        yield role,m.apply_translation([-6,6.5,-13])
