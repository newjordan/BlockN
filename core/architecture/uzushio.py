"""Uzushio-jō: sea pass with a quarter-turn, through-trussed swing bridge. Y up."""
from math import pi
from trimesh.transformations import rotation_matrix
from . import tenshukaku
from .garan import place, slope
from .kigumi import block, wedged_bent, sori
from .orijo import stockade
from .tozan import ring
from .uto import bored


def bearing():
    # Threefold journal stock. Square socket remains fixed between the pier cheeks.
    for role, a, b, r in [('socket', -3, -1.8, .20), ('bush', -3, -1.8, .20),
                          ('thrust', -1.8, -1.5, .30), ('keeper', -3.3, -3, .28)]:
        yield role, ring(a/3, b/3, r, role=='socket').apply_scale(3).apply_transform(
            rotation_matrix(-pi/2, [1,0,0]))
    yield 'kingpin', bored(-1.36, -.5, -.12, .12, -.12, .12, -1.14).apply_scale(3).apply_transform(
        rotation_matrix(pi/2, [0,0,1]))
    for sign in (1, -1):
        key = block(-.12,.12,-3.54,-3.30,-1.08,1.08)
        v = key.vertices
        seam = sign*(v[:,1]+3.42) < 0
        v[seam,1] = -3.42 + v[seam,2]/14
        yield ('upperkey' if sign==1 else 'lowerkey'), key


def road(start, end, rise):
    for i in range(start*5,end*5):
        yield 'plank', block(i/5,(i+1)/5,0,.16,-3,3)
    for z in (-2.7,-.9,.9,2.7):
        yield 'girder', block(start,end,-.5,0,z-.2,z+.2)
    for z in (-2.7,2.7):
        yield 'chord', block(start,end,rise,rise+.28,z-.18,z+.18)
        for x in range(start,end+1,2):
            yield 'queen', block(max(start,x-.1),min(end,x+.1),.16,rise,z-.12,z+.12)
            if x==end:
                break
            def rake(u,v):
                t = (u-x-.1)/1.8
                return .16+(rise-.32)*(t if (x-start)%4 else 1-t)
            yield slope('webbrace',x+.1,x+1.9,z-.1,z+.1,rake,.16)
            for i in range(8):
                a = x+.19+i*.22
                yield 'lattice', block(a,a+.06,.16,rise,z+.12,z+.17)


def swing(stop):
    if stop not in range(13):
        raise ValueError('outside quarter turn')
    spin = rotation_matrix(stop*pi/24,[0,1,0])
    for role,m in bearing():
        yield role, m if role=='socket' else m.apply_transform(spin)
    yield 'saddle', block(-3,3,-1.5,-.5,-3,3).apply_transform(spin)
    for role,m in road(-20,20,3.8):
        yield role,m.apply_transform(spin)
    for x in range(-18,19,4):
        yield 'strut', block(x-.14,x+.14,4.08,4.34,-2.88,2.88).apply_transform(spin)


def approach(closed):
    yield from road(21,57,1.24)
    if closed:
        yield 'toe', block(20,21,0,.16,-3,3)
        for z in (-2.7,-.9,.9,2.7):
            yield 'tonguebeam', block(20,21,-.5,0,z-.2,z+.2)
    for x in range(22,56,4):
        for z in (-2.7,2.7):
            yield 'pile', block(x-.48,x+.48,-17,-14,z-.48,z+.48)
        yield from place(wedged_bent(2.7,0,-14,-1),x,0,1)
        yield 'transom', block(x-.32,x+.32,-1,-.5,-3.2,3.2)
        if x<54:
            for z in (-2.7,2.7):
                for y in (-12,-7,-3):
                    yield 'wale', block(x+.2,x+3.8,y,y+.32,z-.17,z+.17)
                for s in (-1,1):
                    yield slope('raker',x+.2,x+3.8,z+s*.3-.1,z+s*.3+.1,
                                lambda u,v: -7.5+s*2.6*(u-x-2),.26)
    for j in range(10):
        w = 20+.18*(9-j)
        yield 'cliff', block(77-w,77+w,-17+j*1.6,-15.4+j*1.6,16-w-3,16+w+3)
    yield 'court', block(57,97,-1,.16,-7,39)
    for z in (-6.6,38.6):
        yield from raised(stockade(39),57.4,z,-.66)
    for x in (57.5,96.5):
        for role,m in place(stockade(34),x,3.7,1):
            yield role,m.apply_translation([0,-.66,0])
    for x in (60,65):
        for z in (-4,4):
            yield 'gatepost', block(x-.3,x+.3,.16,6,z-.3,z+.3)
        yield 'lintel', block(x-.32,x+.32,6,6.6,-5,5)
    yield from place(sori(6,4,2,2,6.6),62.5,0,1)
    yield from raised(tenshukaku.members(),77,21,.16)


def raised(stock,x,z,y):
    for role,m in place(stock,x,z):
        yield role,m.apply_translation([0,y,0])


def members(stop=6):
    yield 'sea', block(-106,106,-18,-17,-46,46)
    yield 'pier', block(-3,3,-17,-4.5,-3,3)
    for s in (-1,1):
        yield "jaw", block(s*1.68-.72,s*1.68+.72,-3,-1.8,-.96,.96)
        yield "cheekpile", block(s*1.8-.6,s*1.8+.6,-4.5,-3,-.96,.96)
    yield from swing(stop)
    # Mirror the shore without reversing the keeps' front elevations.
    for role,m in approach(stop==0):
        mirror = m.copy().apply_scale([-1,1,1])
        yield role,m
        yield role,mirror
