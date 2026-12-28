"""Sōkyō: sutra library slung between two five-storey cliff pagodas (Y up)."""
import numpy as np
import trimesh
from . import gojunoto
from .garan import place
from .kigumi import block, mitesaki, sori, wedged_bent
from .uto import bored


def crown(x):
    return 32-28*(x/34)**2


def draw(mesh):
    # Broach the same taper through all five leaves, wider at the driving end.
    v = mesh.vertices
    mask = (abs(v[:, 1]) < .05) & (abs(v[:, 0]) < .05)
    v[mask, 0] *= 3
    v[mask, 1] *= 4-v[mask, 2]
    return mesh


def hanger():
    """Local head at origin. Foot mortise at -2 is perpendicular to head."""
    upper = draw(bored(-.32,.32,-1,.68,-.24,.24,0))
    lower = bored(-.24,.24,-.55,1,-.32,.32,0)
    v = lower.vertices
    v[abs(v[:,1])<.05,:2] *= 4
    v[:,[0,2]] = v[:,[2,0]]*[-1,1]
    lower.apply_translation([0,-2,0])
    for m in (upper,lower):
        m.update_faces(~np.all(m.triangles[:,:,1]==-1,axis=1))
    result = trimesh.util.concatenate([upper,lower])
    result.merge_vertices()
    return result


def station(x):
    key = block(-.04,.04,-.04,.04,-1.36,1.36)
    yield 'drawkey',draw(key)
    stem = hanger()
    v = stem.vertices
    v[v[:,1]<-.99,1] -= crown(x)+.24
    yield 'sling',stem
    # Adjacent plies break joints on opposite sides of the nominal panel line.
    for role,a,b,shift in [('outer',-.96,-.60,-.55),('inner',-.60,-.24,.55),
                            ('inner',.24,.60,-.55),('outer',.60,.96,.55)]:
        l = -2 if x==-32 else -2+shift
        r = 2 if x==32 else 2+shift
        leaf = bored(l,r,-.88,.88,a,b,0)
        v = leaf.vertices
        outside = abs(v[:,0])>1
        v[outside,1] += crown(x+v[outside,0])-crown(x)
        yield role,draw(leaf)


def span():
    for x in range(-32,33,4):
        for z in (-12,12):
            for role,m in station(x):
                yield role,m.apply_translation([x,crown(x),z])
            yield 'footpin',block(x-1.12,x+1.12,-2.4,-2.08,z-.16,z+.16)
        for s in (-1,1):
            c = x+s*.62
            yield 'transom',block(c-.30,c+.30,-2.08,-1.18,-12.55,12.55)
        if abs(x)<=16:
            tie = block(x+.34,x+.68,-.21,.21,-11.76,11.76)
            tie.vertices[:,1] += crown(tie.vertices[:,0])
            yield 'windtie',tie
    for z in range(-10,11,2):
        yield 'stringer',block(-34,34,-1.18,-.2,z-.25,z+.25)
    for j in range(272):
        x = -34+j*.25
        yield 'board',block(x,x+.25,-.2,0,-10.55,10.55)
        for z in (-10,10):
            yield 'baluster',block(x,x+.085,0,1.15,z-.05,z+.05)
    for z in (-10,10):
        yield 'rail',block(-34,34,1.15,1.31,z-.1,z+.1)


def library():
    for level in range(3):
        h = level*6
        for z in (-6,-2,2,6):
            yield from wedged_bent(12,z,h,h+4)
            for x in (-8,-4,4,8):
                yield 'pillar',block(x-.2,x+.2,h,h+4,z-.54,z-.14)
            yield 'summer',block(-12.4,12.4,h+4,h+4.48,z-.54,z+.23)
        for side in (-1,1):
            z = side*6
            for x in range(-12,13,4):
                if not x:
                    yield 'pillar',block(-.2,.2,h,h+4,z-.2,z+.2)
                yield from mitesaki(x,h+4.48,z,side)
            for j in range(120):
                x = -12+j*.2
                if j%20 not in (0,19):
                    yield 'renji',block(x,x+.07,h,h+3.35,z-.05,z+.05)
            # Scroll pigeonholes face the central processional aisle.
            for i in range(-3,3):
                a = i*4+.35
                for k in range(9):
                    x = a+k*.4
                    yield 'stile',block(x,x+.06,h,h+3,z/2-.4,z/2+.4)
                    if k==8:
                        continue
                    for j in range(6):
                        y = h+j*.5
                        yield 'shelf',block(x+.06,x+.4,y,y+.06,z/2-.4,z/2+.4)
                        yield 'sutra',block(x+.09,x+.37,y+.06,y+.36,z/2-.32,z/2+.32)
            yield 'keta',block(-13,13,h+6.28,h+6.56,side*7.8-.24,side*7.8+.24)
        if level<2:
            for j in range(-24,25):
                x = j*.5
                yield 'joist',block(x-.1,x+.1,h+4.48,h+5.8,-6.4,6.4)
            for j in range(64):
                z = -6.4+j*.2
                yield 'board',block(-12.5,12.5,h+5.8,h+6,z,z+.2)
            yield from sori(15,9.4,3.1,1.45,h+6.45,9)
        else:
            yield from sori(15,9.4,9.1,5.1,h+6.45,24)
            yield 'ridge',block(-6,6,h+11.55,h+12,-.33,.33)


def members():
    yield from span()
    yield from library()
    for sign in (-1,1):
        yield from place(gojunoto.members(),sign*51,0)
        for j in range(36):
            for k in range(12):
                z = (k-6)*4
                a,b = sorted((sign*(34-j*.25),sign*69))
                yield 'ishi',block(a,b,-j-1,-j,z,z+4)
        for z in (-12,12):
            a,b = sorted((sign*34,sign*37))
            yield 'abutment',block(a,b,0,5.2,z-1.4,z+1.4)
