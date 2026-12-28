"""Imagined Salzburg festival basilica. Larch barrel and five onion belfries, Y up."""
from math import sin, cos, pi
from core.architectural_geometry import extrude_profile
from .akita import rod
from .garan import place
from .kigumi import block


def polar(a,r,t=0):
    return r*cos(a)-t*sin(a), 10+r*sin(a)+t*cos(a)


def rib():
    # Splayed stop-splay joints; each radial table is interrupted by a
    # rectangular keyway filled from opposite faces by two oak wedges.
    def edge(i, side):
        points = [(11.5,0),(12.5,0)]
        if 0<i<16:
            points = [(11.5,0),(11.65,0),(11.65,-.41),(11.88,-.13),
                      (11.88,side*.16),(12.12,side*.16),(12.12,.13),
                      (12.35,.41),(12.35,0),(12.5,0)]
        return [polar(i*pi/16,r,t) for r,t in points]
    for i in range(16):
        yield 'arch',extrude_profile(edge(i,1)+edge(i+1,-1)[::-1],.64)
        if i:
            for s in (-1,1):
                m = block(0,1,0,1,-.32,.32)
                for v in m.vertices:
                    v[:2] = polar(i*pi/16,11.88+.24*v[0],s*.16 if v[1] else v[2]*.28)
                if m.volume<0:
                    m.invert()
                yield 'lock' if s>0 else 'draw',m


def tower():
    # Octagonal drum, corbelled balconies and double onion lantern.
    def pt(i,r,h):
        return (r*cos(i*pi/4),h,r*sin(i*pi/4))
    for i in range(8):
        yield 'mast',rod(pt(i,4,0),pt(i,4,25),.36)
        for h in range(0,25,5):
            yield 'ring',rod(pt(i,4,h),pt(i+1,4,h),.24)
            yield 'brace',rod(pt(i,4,h),pt(i+1,4,h+5),.14)
            if h<20:
                for k in range(19):
                    y = h+.25+k*.24
                    yield 'clad',rod(pt(i,4.37,y),pt(i+1,4.37,y),.13)
        for h in (10,20,25):
            yield 'balcony',rod(pt(i,3,h),pt(i,5.3,h),.23)
            yield 'balcony',rod(pt(i,5.3,h),pt(i+1,5.3,h),.22)
            yield 'brace',rod(pt(i,4,h-2),pt(i,5.2,h),.13)
        yield 'lamp',rod(pt(i,1.6,35),pt(i,1.6,39),.18)
        for h in (35,39):
            yield "ring",rod((0,h,0),pt(i,1.8,h),.18)
            yield "ring",rod(pt(i,1.8,h),pt(i+1,1.8,h),.16)
    yield 'spire',rod((0,0,0),(0,49,0),.28)
    profile = [(5.4,25),(3.6,26),(4.8,28),(5,29),(4.6,30.5),(2,33),(1.8,35),
               (1.8,39),(3,40),(2.8,41),(.8,44),(.3,48)]
    for (a,h),(b,j) in zip(profile,profile[1:]):
        if h==35:
            continue
        for i in range(32):
            m = block(0,1,0,1,0,1)
            for v in m.vertices:
                u,y,w = v
                v[:] = pt((i+1-w)/4,(b if y else a)+.13*u,j if y else h)
            if m.volume<0:
                m.invert()
            yield 'copper' if i%4 else 'gilt',m
    yield 'gilt',rod((0,48,0),(0,50,0),.38)
    yield 'gilt',rod((-1,49.3,0),(1,49.3,0),.17)


def members():
    for x in (-19,19):
        for z in (-36,36):
            yield from place(tower(),x,z)
    yield from place(tower(),0,44,scale=1.32)
    for z in range(-36,37,3):
        yield from place(rib(),0,z)
        for s in (-1,1):
            x = s*12
            yield 'mast',block(x-.5,x+.5,0,10,z-.32,z+.32)
            yield 'ishi',block(x-.7,x+.7,-.6,0,z-.65,z+.65)
            if z<36:
                yield 'brace',rod((x,2,z),(x,9,z+3),.14)
                for k in range(9):
                    yield 'screen',rod((x,1,z+.4+k*.275),(x,9,z+.4+k*.275),.06)
        if z%6==0:
            yield 'pendant',rod((0,18,z),(0,21.5,z),.08)
            for i in range(16):
                x,y = polar(i*pi/8,1.6)
                yield 'gilt',rod((0,18,z),(x,17,z+y-10),.055)
                yield 'flame',rod((x,17,z+y-10),(x,17.6,z+y-10),.12)
    for i in range(17):
        x,y = polar(i*pi/16,12.67)
        yield 'purlin',rod((x,y,-37),(x,y,37),.17)
    for i in range(96):
        for k in range(-148,148):
            m = block(0,1,0,1,k/4,k/4+.25)
            for v in m.vertices:
                v[:2] = polar((i+1-v[0])*pi/96,12.84+.11*v[1])
            yield 'kawara' if i%6 else 'copper',m
    for i in range(-88,88):
        yield 'board',block(i/4,i/4+.25,-.25,0,-41,41)
    for s in (-1,1):
        for z in range(-30,31,3):
            yield 'aisle',rod((s*21,0,z),(s*21,6,z),.31)
            yield 'aisle',rod((s*12,10,z),(s*21,6,z),.23)
            yield 'brace',rod((s*21,3,z),(s*16.5,8,z),.16)
        for k in range(30):
            for j in range(-124,124):
                m = block(12+k*.32,12+(k+1)*.32,0,.12,j/4,j/4+.25)
                m.vertices[:,1] += 10.26-(m.vertices[:,0]-12)*4/9
                m.vertices[:,0] *= s
                if s<0:
                    m.invert()
                yield 'kawara',m
    for x in (-12,12):
        for y in (1,9):
            yield "ring",rod((x,y,-36),(x,y,36),.19)
    for z in (-36,36):
        yield "ring",rod((-12,10,z),(12,10,z),.23)
        for i in range(48):
            a,b = i*pi/48,(i+1)*pi/48
            yield 'rose',rod((0,12,z),(*polar(a,8),z),.09)
            yield 'gilt',rod((*polar(a,8),z),(*polar(b,8),z),.15)
    yield 'stage',block(-10,10,0,1,24,35)
    for i in range(-30,31):
        x = i*.3
        h = 9+7*abs(cos(i*pi/15))-.1*abs(i)
        yield 'pipe',rod((x,1,32),(x,h,32),.143)
        yield 'gilt',rod((x,h,32),(x,h+.25,32),.16)
    for z in range(-26,21,2):
        for x in (-6,6):
            yield 'board',block(x-4,x+4,.41,.5,z,z+.55)
            yield 'pew',block(x-4,x+4,.5,1.1,z,z+.11)
            for dx in (-3,0,3):
                yield 'pew',block(x+dx-.1,x+dx+.1,0,.41,z,z+.55)
