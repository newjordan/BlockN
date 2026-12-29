"""Sendai Kaze — imagined Tanabata wind nave. Metres, Y up."""
from math import pi, sin, cos
import trimesh
from .garan import place, slope
from .woolhall import block, cut_stock

BAYS = range(-48,49,12)
LANES = range(-8,9,4)
DYES = ['rose','jade','amber','iris','sky']


def lock(taper=.12):
    """Outboard half of transverse beam; falling key bears flat on its head."""
    xs = [-.62,-.37,.37,.62]
    zs = [-.62,-.35,-.15,.15,.35,.62]
    post = cut_stock(xs,[.6,22,23,23.35,23.7],zs,
                     lambda i,j,k: not j or i==1 and 1<=k<=3 and not(j==2 and k==2))
    key = block(-1,1,23,23.35,-.15,.15)
    for m in post,key:
        x,y,z = m.vertices.T
        y[y==23.35] -= taper*x[y==23.35]
    yield 'pillar',post
    yield 'beam',cut_stock(xs,[22,23],[-11,-.35,.35,2],lambda i,j,k: i!=1 or k!=1)
    yield 'key',key


def pivot(x,z):
    return [x,20,z]


def cascade(n):
    """Rigid festival pendant and rocking journal, local X axle."""
    yield 'axle',trimesh.creation.cylinder(.23,6.6,sections=24,segment=[[-3.3,0,0],[3.3,0,0]])
    yield 'cord',block(-.07,.07,-1.4,0,-.07,.07)
    for i in range(16):
        for j in range(10):
            m = block(0,1,0,1,1.22,1.32)
            for v in m.vertices:
                a,b,r = (i+v[0])*pi/8,(j+v[1]-5)*.28,v[2]
                v[:] = r*cos(b)*sin(a),-2.6+r*sin(b),r*cos(b)*cos(a)
            yield 'gold' if j in (0,9) else DYES[(n+i//4)%5],m
        for j in range(14):
            m = block(-.13,.13,0,1,-.024,.024)
            for v in m.vertices:
                u,t,w = v
                t += j
                a = i*pi/8+.07*t
                r = .87+.11*sin(t+i)-w
                v[:] = r*sin(a)+u*cos(a),-3.48-t*(.68+.07*cos(i*pi/2)),r*cos(a)-u*sin(a)
            yield 'gold' if j in (3,12) else DYES[(n+i%2)%5],m


def bay():
    for x in (-2.5,2.5):
        for z in LANES:
            yield 'hanger',block(x-.28,x+.28,20.5,22,z-.28,z+.28)
            # Annular cheeks with 20 mm running clearance
            for i in range(24):
                m = block(x-.42,x+.42,0,1,.25,.52)
                for v in m.vertices:
                    a,r = (i+v[1])*pi/12,v[2]
                    v[1:] = 20+r*sin(a),z+r*cos(a)
                yield 'gold',m
        for s in (-1,1):
            z = s*11
            yield from place(lock(),x,z,0 if s>0 else 2)
            yield 'ishi',block(x-.95,x+.95,0,.6,z-.95,z+.95)
            yield 'red',block(x-.24,x+.24,23.7,24,z-.24,z+.24)
            for j in range(4):
                w = .54+j*.44
                yield 'red' if j%2 else 'gold',block(x-w,x+w,24+j*.3,24.3+j*.3,z-.53,z+.53)
    for s in (-1,1):
        yield 'nuki',block(-6,6,25.2,25.7,s*11-.45,s*11+.45)
        for j in range(16):
            yield 'board',block(-6,6,0,.32,s*12+j*.25-2,s*12+j*.25-1.75)
        for j in range(60):
            yield 'renji',block(j*.2-6,j*.2-5.94,.32,1.62,s*13-.05,s*13+.05)
        yield 'red',block(-6,6,1.62,1.78,s*13-.1,s*13+.1)
        for j in range(10):
            yield 'seat',block(j*1.2-5.94,j*1.2-4.86,.32,.84,s*12-.35,s*12+.35)
        for x in (-2.5,2.5):
            yield "red",block(x-.2,x+.2,9,9.42,min(s*11,s*12.5),max(s*11,s*12.5))
        for j in range(6):
            x = j*2-5
            yield 'cord',block(x-.05,x+.05,6,9,s*12.9-.05,s*12.9+.05)
            yield 'amber',block(x-.42,x+.42,4.8,6,s*12.9-.42,s*12.9+.42)
        yield 'red',block(-6,6,9,9.42,s*12.9-.4,s*12.9+.4)
    def roof(x,z):
        return 25.2+7*(1-abs(z)/15)**2+.92*(x/6)**6
    for j in range(-20,20):
        for i in range(48):
            x,z = i/4-6,j*.75
            yield slope('kawara',x,x+.25,z,z+.75,roof,.13)
            if i%2==0:
                yield slope('taruki',x,x+.14,z,z+.75,lambda a,b:roof(a,b)-.28,.28)
    for x in (-2.5,2.5):
        for z in range(-10,11):
            yield 'red',block(x-.18,x+.18,23,roof(x,z)-.23,z-.16,z+.16)
    yield 'ridge',block(-6,6,32.2,32.85,-.24,.24)


def action():
    for i,x in enumerate(BAYS):
        for j,z in enumerate(LANES):
            for r,m in cascade(i+j):
                yield r,m.apply_translation(pivot(x,z))


def members():
    for x in BAYS:
        yield from place(bay(),x,0)
        for i in range(24):
            yield 'approach',block(x-6+i*.5,x-5.5+i*.5,-.25,0,-14,14)
    yield from action()
