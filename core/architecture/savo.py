"""Savonian rafting festival palace. Five spillways below a spruce beacon.
Invented arrangement, ideal running fits; Y up, metres.
"""
from math import pi
import trimesh
from .kigumi import block, wedged_bent
from .woolhall import cut_stock, brace
from .erzgebirge import wheel
from .kenroku import sector


def gate(angle):
    """Pair of square-pinned hanging stiles on a common rotating head."""
    if not 0 <= angle <= pi/2:
        raise ValueError('gate travel')
    rot = trimesh.transformations.rotation_matrix(-angle,[1,0,0])
    x = [-2.55,-1.79,-1.56,-1.44,-1.21,1.21,1.44,1.56,1.79,2.55]
    y = [-.4,-.06,.06,.4]
    z = [-.4,-.15,.15,.4]
    shaft = cut_stock(x,y,z,lambda i,j,k:not (
        (k==1 and i not in (0,4,8)) or (j==1 and i in (2,6))))
    yield 'shaft',shaft.apply_transform(rot)
    for s in (-1,1):
        a = 1.5*s
        m = cut_stock([a+t for t in (-.29,-.06,.06,.29)],[-2.8,*y[1:],.58],
                      [-.15,.15],lambda i,j,k:(i,j)!=(1,1))
        yield 'stile',m.apply_transform(rot)
        yield 'pin',block(a-.06,a+.06,-.06,.06,-.56,.56).apply_transform(rot)
        for role,m in [('journal',trimesh.creation.cylinder(.25,.9,sections=48)),
                       ('collar',trimesh.creation.annulus(.25,.53,height=.7,sections=48))]:
            m.apply_transform(trimesh.transformations.rotation_matrix(pi/2,[0,1,0]))
            if role=='journal': m.apply_transform(rot)
            yield role,m.apply_translation([3*s,0,0])
        yield 'crutch',block(3*s-.35,3*s+.35,-3,-.53,-.4,.4)
    for i in range(8):
        b = -2.8+.29*i
        yield 'slat',block(-2.34,2.34,b,b+.28,.15,.31).apply_transform(rot)


def arm(angle):
    for role,m in gate(angle):
        yield role,m.apply_translation([0,7,34])
    # Bed falls one in ten. The dry inspection walks remain level.
    for i in range(96):
        z = 12+i*.5
        m = block(-2.6,2.6,-.28,0,z,z+.5)
        m.vertices[:,1] += 4.1-(m.vertices[:,2]-34)*.1
        yield 'bed',m
        for s in (-1,1):
            x = 2.5*s
            m = block(x-.1,x+.1,0,1.6,z,z+.5)
            m.vertices[:,1] += 4.1-(m.vertices[:,2]-34)*.1
            yield 'bank',m
            yield 'board',block(s*4.6-2,s*4.6+2,3.78,4,z,z+.5)
    for z in range(14,60,4):
        h = 3.82-(z-34)*.1
        yield 'bearer',block(-2.6,2.6,h-.45,h,z-.22,z+.22)
        for s in (-1,1):
            for d,top in [(2,h-.45),(3,3.3),(6,3.3)]:
                x = d*s
                yield 'pile',block(x-.26,x+.26,-.4,top,z-.26,z+.26)
    for s in (-1,1):
        for d in (3,6):
            yield 'sill',block(d*s-.25,d*s+.25,3.3,3.78,12,60)
        for j in (0,1,2,4,5):
            z = 15+7*j
            m = trimesh.creation.cylinder(.39,5,sections=16)
            m.apply_transform(trimesh.transformations.rotation_matrix(.0996686525,[1,0,0]))
            yield 'pine',m.apply_translation([s*.65,4.5-(z-34)*.1,z])
    for z in range(18,51,4):
        yield from wedged_bent(6,z,4,14)
        yield 'king',block(-.22,.22,13.71,24,z-.2,z+.2)
        for s in (-1,1):
            yield 'strut',brace(s*5.6,13.71,z,-5.6*s,9.8)
            yield 'knee',brace(s*5.7,10,z,-3*s,3.35)
    yield 'ridge',block(-.24,.24,24,24.5,16,52)
    for s in (-1,1):
        yield 'plate',block(6*s-.24,6*s+.24,14,15,16,52)
    for j in range(90):
        z = 16+j*.4
        for i in range(-20,20):
            for role,w,b,t in [('shake',.4,0,.13),('rib',.15,-.34,0)]:
                if role=='rib' and j%2: continue
                a = .4*i
                m = block(a,a+w,b,t,z,z+.4)
                m.vertices[:,1] += 24.5-1.52*abs(m.vertices[:,0])
                yield role,m


def members(angle=.86):
    yield from wheel(arm(angle),5)
    # Stacked beacon: progressively narrower red drums and shingled skirts.
    for h,r in [(0,12),(16,9),(29,6),(38,3)]:
        top = h+r+4 if r!=6 else 38
        for i in range(100):
            a,b = i*pi/50,(i+1)*pi/50
            yield 'wall',sector(a,b,h,r-.4,r,top-h)
            if i%5==0:
                yield 'mast',sector(a,a+.04,h,r,r+.45,top-h)
            yield 'floor',sector(a,b,top-.35,.1,r,.35)
            for j in range(20):
                d = r+5-.25*j
                yield 'kawara',sector(a,b,top-3.99+j*.21,d-.25,d,.18,-.21)
    for i in range(50):
        yield 'spire',sector(i*pi/25,(i+1)*pi/25,45,.06,2,.3,-10).apply_translation([0,10,0])
