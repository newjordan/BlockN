"""Kiba timber basin: hinged boom pens, wharf derricks and stickered lumber."""
from math import sin, cos, pi
import trimesh
from .kigumi import block, wedged_bent


STANDS = range(-35,36,10)


def roundwood(role, radius, a, b):
    return role, trimesh.creation.cylinder(radius, sections=12, segment=[a,b])


def rack():
    for z in (2,5,8,11):
        for k in range(4):
            y = 2.3*k
            yield from wedged_bent(2.6,z,y,y+2)
            yield 'cap',block(-3,3,y+2,y+2.3,z-.24,z+.24)
        for s in (-1,1):
            r = block(min(0,3.6*s),max(0,3.6*s),10.16,10.38,z-.15,z+.15)
            r.vertices[:,1] -= s*r.vertices[:,0]*.3
            yield 'rafter',r
            shoe = block(s*2.6-.18,s*2.6+.18,9.2,9.38,z-.14,z+.14)
            top = shoe.vertices[:,1]>9.3
            shoe.vertices[top,1] = 10.16-.3*abs(shoe.vertices[top,0])
            yield 'packer',shoe
    for s in (-1,1):
        x = s*2.87
        for k in range(4):
            for i in range(3):
                z = 2+3*i
                y = .25+2.3*k
                brace = block(x-.07,x+.07,y,y+.2,z,z+3)
                brace.vertices[:,1] += .45*abs(brace.vertices[:,2]-z-3*(i%2))
                yield 'brace',brace
    for i in range(60):
        x = (i-29.5)*.12
        m = block(x-.06,x+.06,10.38,10.47,1,12)
        m.vertices[:,1] -= abs(m.vertices[:,0])*.3
        yield 'shingle',m
    for k in range(3):
        for row in range(6):
            y = 2.3*(k+1)+row*.19
            for z in (2,5,8,11):
                yield 'sticker',block(-2.22,2.22,y,y+.06,z-.06,z+.06)
            for j in range(10):
                x = (j-4.5)*.44
                yield 'cedar' if (j+row)%3 else 'pine',block(x-.2,x+.2,y+.06,y+.19,1.5,11.5)


def derrick():
    yield 'plinth',block(-.8,.8,0,.34,-2.8,-1.2)
    yield roundwood('mast',.32,(0,.34,-2),(0,9,-2))
    yield roundwood('drum',.53,(0,.54,-2),(0,1.88,-2))
    for y in (.49,1.93):
        yield roundwood('rim',.64,(0,y-.05,-2),(0,y+.05,-2))
    for i in range(6):
        a = i*pi/3
        yield roundwood('lever',.065,(.45*cos(a),1.15,-2+.45*sin(a)),
                        (1.7*cos(a),1.15,-2+1.7*sin(a)))
    for i in range(48):
        def coil(t):
            return (.56*cos(t*pi/8),1.41+.008*t,-2-.56*sin(t*pi/8))
        yield roundwood('rope',.033,coil(i),coil(i+1))
    for s in (-1,1):
        x = s*.42
        yield 'jib',block(x-.12,x+.12,6.7,7.14,-9,-1.5)
        yield roundwood('strut',.135,(x,2.6,-2),(x,6.88,-7.1))
        yield roundwood('stay',.045,(0,8.7,-2),(x,7,-8.8))
    for h in (2.6,6.92):
        yield roundwood('bolt',.095,(-.65,h,-2),(.65,h,-2))
    yield roundwood('axle',.08,(-.64,6.92,-8.5),(.64,6.92,-8.5))
    yield roundwood('guide',.085,(.56,6.92,-2),(.74,6.92,-2))
    for x,z in ((.65,-2),(0,-8.5)):
        yield roundwood('sheave',.34,(x-.08,6.92,z),(x+.08,6.92,z))
    for a,b in [((.56,1.794,-2),(.65,7.28,-2)),((.65,7.28,-2),(0,7.28,-8.5)),
                ((0,7.28,-8.5),(0,6.92,-8.86)),((0,6.92,-8.86),(0,3,-8.86))]:
        yield roundwood('rope',.033,a,b)
    for x in (-2,2):
        yield roundwood('sling',.045,(0,3,-8.86),(x,1.7,-8.86))
    yield roundwood('load',.31,(-3.8,1.6,-8.86),(3.8,1.6,-8.86))


def basin():
    yield 'water',block(-44,44,-2.3,-2,-34,14)
    for x in range(-40,41,10):
        for i in range(7):
            z = -4-4*i
            yield roundwood('pin',.09,(x,-2.6,z),(x,-1.42,z))
            if i<6:
                y = -2+.145*(-1)**i
                yield roundwood('boom',.145,(x,y,z+.15),(x,y,z-4.15))
        if x<40:
            yield roundwood('gate',.16,(x,-1.84,-28),(x+10,-1.84,-28))
            for j in range(24):
                z = -11-j*.67
                r = .21+.02*((j+x)%5)
                yield roundwood('log',r,(x+.7,-1.96,z),(x+9-j%4*.3,-1.96,z))


def members():
    yield from basin()
    for x in range(-39,40,3):
        for z in (-3,0,3,6,9,12):
            yield roundwood('pile',.29,(x,-5,z),(x,-.84,z))
        yield 'bearer',block(x-.24,x+.24,-.84,-.44,-4,13)
    for z in range(-4,14):
        yield 'joist',block(-40,40,-.44,-.14,z-.14,z+.14)
    for i in range(320):
        x = -40+i*.25
        yield 'board',block(x,x+.245,-.14,0,-4,13)
    for x in STANDS:
        for stock in (rack(),derrick()):
            for role,m in stock:
                yield role,m.apply_translation([x,0,0])
