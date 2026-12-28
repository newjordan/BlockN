"""Crow keep study: Inui tower and an open tsukimi pavilion over the moat."""
from core.architectural_geometry import extrude_profile
from . import kumamoto, renritsu, tenshukaku as dai
from .kigumi import block, sori, tokyo, wedged_bent


def hooks():
    # Distance from centre, height. A continuous downstand hooks behind
    # the raised outer lip of each projecting sleeper. Lift off vertically.
    seam = [(5.4,10.32),(5.56,10.32),(5.56,10.18),(5.8,10.18),
            (5.8,10.32),(6,10.32)]
    path = [(0,10.6),(5.4,10.6),*seam,(6,10.6),(6.32,10.6),(6.32,10)]
    profile = path[:0:-1]+path[:1]+[(-z,y) for z,y in path[1:]]
    for s in dai.SIDES:
        m = extrude_profile(profile,.6)
        m.vertices[:] = m.vertices[:,[2,1,0]]*[-1,1,1]+[s*7.7,0,0]
        yield 'sleeperHook',m
        m = extrude_profile([(s*z,y) for z,y in [*seam,(6,10.6),(5.4,10.6)]],16.64)
        m.vertices[:] = m.vertices[:,[2,1,0]]*[-1,1,1]
        yield 'downstand',m


def rail(length):
    n = round(length/.25)
    for i in range(n):
        x = (i+.5)*length/n
        yield 'red',block(x-.045,x+.045,11,11.88,-.045,.045)
    yield 'red',block(0,length,11.88,12.02,-.1,.1)
    yield 'black',block(0,length,12.02,12.08,-.11,.11)


def pavilion():
    yield from hooks()
    for x in (-7.7,-4,0,4,7.7):
        if abs(x)<7:
            yield 'girder',block(x-.25,x+.25,10,10.6,-5.4,5.4)
        for z in (-5,0,5):
            yield 'ishi',block(x-.58,x+.58,0,.7,z-.58,z+.58)
            yield 'stilt',block(x-.25,x+.25,.7,10,z-.25,z+.25)
        for y in (2,5,8):
            yield 'brace',block(x+.25,x+.41,y,y+.32,-5.5,5.5)
    for z in (-5,0,5):
        for y in (2,5,8):
            yield 'brace',block(-8.2,8.2,y+.32,y+.64,z+.25,z+.41)
    for i in range(25):
        z = (i-12)*.48
        yield 'joist',block(-8,8,10.6,10.88,z-.1,z+.1)
    for i in range(64):
        x = i*.25-8
        yield 'board',block(x,x+.25,10.88,11,-6,6)
    for s in dai.SIDES:
        yield from renritsu.placed(rail(11.6),s*7.8,-5.8,True)
        yield from renritsu.placed(rail(6.5),-7.7 if s<0 else 1.2,5.8)
        yield 'keta',block(6*s-.2,6*s+.2,14.4,14.76,-4.4,4.4)
    yield from renritsu.placed(rail(15.4),-7.7,-5.8)
    for z in (-4,-2,0,2,4):
        yield from wedged_bent(6,z,11,14.4)
        yield 'tie',block(-5.8,5.8,14.4,14.76,z-.16,z+.16)
    for s in dai.SIDES:
        for x in range(-6,7,2):
            yield from tokyo(x,14.76,s*4,s)
    yield from sori(9,7,6.8,3.8,15.1,rows=10)
    yield 'ridge',block(-2.55,2.55,18.9,19.34,-.22,.22)
    yield from dai.hafu(-7,15.48,True)


def members():
    # Replace the second south wall with a door bay; interrupt the tile skirts.
    for role,m in kumamoto.clad(kumamoto.towers()):
        lo,hi = m.bounds
        if lo[0]>25.9 and hi[0]<38.1 and -6.16<=lo[2]<-5.85 and 11<=lo[1]<14.52 and role in ('char','soot','sill','renji'):
            continue
        if role in ('kawara','taruki','fascia') and hi[1]<16 and lo[2]<-6 and lo[0]<33.6 and hi[0]>30.4:
            continue
        yield role,m
    for role,m in dai.walls(6,6,11,1,(0,)):
        if m.centroid[2]<-5.85:
            yield role,m.apply_translation([32,0,0])
    for x in (-5.6,5.6):
        yield from kumamoto.bay(x,0)
    yield from renritsu.placed(pavilion(),32,-18)
    for s in dai.SIDES:
        x = 32+s*1.09
        yield 'stringer',block(x-.11,x+.11,10.58,10.88,-12,-6.2)
        yield from renritsu.placed(rail(5.8),x,-12,True)
    for i in range(29):
        z = -12+i*.2
        yield 'walk',block(30.8,33.2,10.88,11,z,z+.2)
    yield 'water',block(-17,48,-.35,-.1,-30,15)
