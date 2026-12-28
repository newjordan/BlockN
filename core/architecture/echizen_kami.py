"""Imagined Echizen washi festival: a sun fan around a suspended-heart pagoda.
Metres, Y up. Screens shown locked; withdraw the dog by hand to index.
"""
from math import pi, sin, cos
import trimesh
from trimesh.transformations import rotation_matrix
from .gojunoto import members as pagoda
from .hida_school import sector
from .kigumi import block
from .akita import rod

PITCH = pi/12


def wheel(stop):
    turn = rotation_matrix(stop*PITCH,[0,0,1])
    yield 'drive',block(-.15,.15,-.15,.15,2.52,2.92).apply_transform(turn)
    for i in range(24):
        tooth = block(0,1,0,1,2.52,2.84)
        for p in tooth.vertices:
            outer,t,z = p
            a = (i+t)*PITCH
            c,s = cos(a),sin(a)
            r = .62+.22*t if outer else .15/max(abs(c),abs(s))
            p[:] = r*c,r*s,z
        yield 'tooth' if i%2 else 'heel',tooth.apply_transform(turn)


def latch(lift=0):
    yield 'dog',block(.70+lift,1.67+lift,0,.075,2.58,2.78)
    for y in (-.1,.075):
        yield 'guide',block(.95,1.4,y,y+.1,2.5,2.88)
    yield 'keeper',block(.95,1.4,0,.075,2.78,2.88)
    yield 'back',block(.95,1.4,0,.075,2.5,2.58)


def rack(stop,dye):
    yield from wheel(stop)
    yield from latch()
    yield 'shaft',rod((0,0,-2.6),(0,0,2.52),.22)
    for side in (-1,1):
        z = side*2.3
        yield 'bearing',trimesh.creation.annulus(.225,.36,.4,sections=24).apply_translation([0,0,z])
        yield 'stand',block(-.36,.36,-1.5,-.36,z-.2,z+.2)
        yield 'foot',block(-1.5,1.5,-1.7,-1.5,z-.24,z+.24)
        yield 'haunch',rod((side*1.3,-1.5,z),(0,-.42,z),.13)
    yield 'arm',block(.36,1.42,-.18,.18,2.1,2.5)
    turn = rotation_matrix(stop*PITCH,[0,0,1])
    def plank(x,w,y,h,z,d):
        return block(x,x+w,y,y+h,z,z+d).apply_transform(turn)
    for i in range(4):
        yield 'stile',plank(-.09,.18,.22,5.6,-1.88+1.2*i,.16)
    for j in range(5):
        y = .22+j*1.36
        yield 'crossbar',plank(-.19,.1,y,.16,-1.98,3.96)
        if j==4:
            break
        for k in range(3):
            z = -1.72+1.2*k
            yield dye if (j+k)%3==0 else 'paper',plank(-.21,.02,y+.06,1.36,z-.05,1.14)
            for l in range(6):
                yield 'reed',plank(-.14,.04,y+.16+.2*l,.035,z,1.04)


def terrace(level):
    r,h = 17+10*level,4+4*level
    bays = 9+4*level
    step = pi/bays
    for i in range(bays):
        a,b = -pi+i*step,-pi+(i+1)*step
        for k in range(32):
            x = r+10*k/32
            yield 'board',sector(x,x+10/32,h-.18,.18,a,b)
        for x in (r+1,r+5,r+9):
            yield 'summer',sector(x-.22,x+.22,h-1,.46,a,b)
        for q in ([a,b] if i==bays-1 else [a]):
            yield 'joist',sector(r,r+10,h-.54,.36,q-.007,q+.007)
            for x in (r+1,r+5,r+9):
                u,v = x*cos(q),x*sin(q)
                yield 'ishi',block(u-.57,u+.57,0,.5,v-.57,v+.57)
                yield 'pillar',rod((u,.5,v),(u,h-1,v),.32)
                if x != r+1:
                    continue
                for y in range(2,h-1,4):
                    yield 'nuki',sector(r,r+10,y,.3,q-.005,q+.005)
        for x in (r+.2,r+9.8):
            yield 'rail',sector(x-.09,x+.09,h+1.1,.14,a,b)
            for j in range(16):
                q = a+step*(j+.5)/16
                yield 'pale',sector(x-.048,x+.048,h,1.1,q-.001,q+.001)
        q = (a+b)/2
        frame = rotation_matrix(-q,[0,1,0])
        frame[:3,3] = [(r+5)*cos(q),h+1.7,(r+5)*sin(q)]
        for role,m in rack((i+level)%3,('madder','indigo','gold')[level%3]):
            yield role,m.apply_transform(frame)
    # Two open stair flights along the straight ends of the fan.
    for s in (-1,1):
        for j in range(24):
            x = r-3+8*j/24
            y = h-4+(j+1)/6
            yield 'tread',block(*sorted((s*x,s*(x+8/24))),y-.16,y,0,3)
        for z in (.3,2.7):
            yield 'string',rod((s*(r-3),h-4.24,z),(s*(r+5),h-.24,z),.18)
        yield 'landing',block(*sorted((s*(r+5),s*(r+7))),h-.3,h,0,3)
        yield 'pier',rod((s*(r+6),0,2.6),(s*(r+6),h-.3,2.6),.26)


def members():
    yield from pagoda()
    for level in range(5):
        yield from terrace(level)
