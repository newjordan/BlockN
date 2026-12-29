"""Hida Seri — speculative karakuri float treasury. Y up; dimensions in metres."""
import numpy as np
import trimesh
from .woolhall import block, cut_stock, brace
from .kigumi import sori, tokyo
from .mino import sleeve
from .bonsho import rod


BAYS = range(-24,25,12)
REST = .42


def arm(p=.115):
    """Three replaceable square bushings with round running bores along Z."""
    xs = [-2.24,-2-p,-2+p,-p,p,2-p,2+p,2.24]
    yield 'arm',cut_stock(xs,[-.2,-p,p,.2],[-.09,.09],lambda i,j,k:not(i%2 and j==1))
    for x in (-2,0,2):
        m = sleeve(.18,.083,p,False,True)
        m.vertices[:] = m.vertices[:,[1,2,0]]
        yield 'bush',m.apply_translation([x,0,0])


def crown():
    yield 'stage',block(-2.7,2.7,.34,.55,-2.3,2.3)
    for s in (-1,1):
        z = s*1.95
        yield 'runner',block(-2.3,2.3,.08,.34,z-.14,z+.14)
        for x in (-2,2):
            yield 'red',block(x-.1,x+.1,.55,4,z-.1,z+.1)
            yield 'gold',block(x-.24,x+.24,4,4.25,z-.24,z+.24)
        for j in range(-12,13):
            x = j*.15
            yield 'renji',block(x-.035,x+.035,.55,1.22,z-.035,z+.035)
        yield 'red',block(-2,2,1.22,1.33,z-.08,z+.08)
        yield 'tie',block(-2.4,2.4,4.25,4.52,z-.14,z+.14)
        for j in range(-5,6):
            x = j*.37
            yield 'amber',rod([x,3.45,z],[x,4.25,z],.15)
            yield 'gold',rod([x,3.37,z],[x,3.45,z],.11)
    for x in (-1,0,1):
        yield 'robe',trimesh.creation.cone(.39,1.48,sections=12).apply_transform(
            trimesh.transformations.rotation_matrix(-np.pi/2,[1,0,0])).apply_translation([x,.55,0])
        yield 'mask',trimesh.creation.icosphere(subdivisions=1,radius=.23).apply_translation([x,2.17,0])
        for s in (-1,1):
            yield 'robe',rod([x,1.68,0],[x+.47*s,1.93+s*.22,0],.1)
    yield from sori(3.2,3,2.75,1.65,4.45,rows=7)
    yield 'ridge',block(-.75,.75,6.1,6.4,-.25,.25)


def trains(a):
    """Rigid groups: local stock, origin trajectory and Z rotation (scalar or arrays)."""
    d,h = 2*np.cos(a),2*np.sin(a)
    for x in BAYS:
        for level in (1,3):
            for s in (-1,1):
                for z in (-1.5,1.5):
                    yield arm(),(x,2.6+level*h,z+s*.1),s*a
        for level in range(5):
            for side in ((0,) if level%2 else (-1,1)):
                yield [('peg',rod([0,0,-2.18],[0,0,2.18],.08))],(x+side*d,2.6+level*h,0),0
        yield crown(),(x,2.6+4*h,0),0


def floats():
    for stock,origin,angle in trains(REST):
        turn = trimesh.transformations.rotation_matrix(angle,[0,0,1])
        for role,m in stock:
            yield role,m.apply_transform(turn).apply_translation(origin)


def bay(height):
    yield 'board',block(-6,6,-.3,0,-7,7)
    yield 'lacquer',block(-2.8,2.8,1.52,2.27,-2.3,2.3)
    for s in (-1,1):
        z = s*1.95
        yield 'runner',block(-2.3,2.3,2.27,2.52,z-.14,z+.14)
        for x in (-1.75,1.75):
            yield 'wheel',rod([x,.76,z-.23],[x,.76,z+.23],.76)
            yield 'gold',rod([x,.76,z-.32],[x,.76,z+.32],.22)
    for x in (-4.8,4.8):
        for u in (-5,0,5):
            yield 'ishi',block(x-.56,x+.56,0,.62,u-.56,u+.56)
            yield 'post',block(x-.37,x+.37,.62,height-1,u-.37,u+.37)
            if u:
                yield from tokyo(x,height-.46,u,u/5)
            yield 'brace',brace(x,height-3,u,-np.sign(x)*2,2)
        yield 'tie',block(x-.22,x+.22,height-1,height-.46,-5.6,5.6)
    for z in (-5,0,5):
        yield 'keta',block(-5.3,5.3,height-1,height-.46,z-.24,z+.24)
    for s in (-1,1):
        yield "keta",block(-5.4,5.4,height+.18,height+.43,5.64*s-.18,5.64*s+.18)
    yield "king",block(-.24,.24,height-.46,height+5,-.24,.24)
    for j in range(12):
        y = j*(height-1)/12
        yield 'plaster',block(-4.8,4.8,y,y+(height-1)/12,5.38,5.52)
        yield 'nuki',block(-5,5,y,y+.14,5.23,5.38)
    for s in (-1,1):
        for j in range(-24,25):
            z = .19*j
            yield 'renji',block(s*5.23-.07,s*5.23+.07,0,height-1,z-.05,z+.05)
        for j in range(10):
            y = j*(height-1)/10
            yield 'nuki',block(s*5.12-.07,s*5.12+.07,y,y+.16,-5,5)
    yield from sori(6,7,5.65,5,height,rows=24)
    yield 'ridge',block(-.35,.35,height+5,height+5.43,-1.7,1.7)
    for s in (-1,1):
        for j in range(14):
            z = s*(1.45+.007*j*j)
            yield 'shachi',block(-.2,.2,height+5.43+.13*j,height+5.56+.13*j,z-.25,z+.25)


def members():
    for x in BAYS:
        for r,m in bay(25-abs(x)/3):
            yield r,m.apply_translation([x,0,0])
    yield from floats()
