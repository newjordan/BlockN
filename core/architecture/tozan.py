"""Tozan-jō: three counterbalanced timber inclines beneath two hill keeps (Y up)."""
from math import atan, cos, sin, pi, hypot
import trimesh
from trimesh.transformations import rotation_matrix
from . import tenshukaku
from .garan import place, slope
from .kigumi import block, sori
from .uto import bored

GRADE = atan(.25)
LENGTH = hypot(60,15)


def ring(a,b,radius,square_out=False):
    """Wheel or journal box. Match angular divisions at each bearing surface."""
    v,f = [],[]
    n = 48
    for z in (a,b):
        for outer in (True,False):
            for i in range(n):
                x,y = cos(i*pi/24),sin(i*pi/24)
                r = ((.32 if outer else .12)/max(abs(x),abs(y))
                     if outer==square_out else radius)
                v.append((r*x,r*y,z))
    for i in range(n):
        j = (i+1)%n
        for p,q,u,w in ((i,j,j+2*n,i+2*n),(j+n,i+n,i+3*n,j+3*n),
                        (i,i+n,j+n,j),(i+2*n,j+2*n,j+3*n,i+3*n)):
            f.extend([(p,q,u),(p,u,w)])
    return trimesh.Trimesh(v,f,process=False)


def wheelset(angle=0):
    spin = rotation_matrix(angle,[0,0,1])
    yield 'spindle',block(-.12,.12,-.12,.12,-.76,.76).apply_transform(spin)
    for s in (-1,1):
        yield 'box',ring(*sorted((s*.48,s*.76)),.20,True)
        for role,m in place(end(),0,0,1-s):
            yield role,m.apply_transform(spin)


def end():
    yield 'bush',ring(.48,.76,.20)
    yield 'wheel',ring(.76,1,.48)
    # Local X becomes Z; the through key runs across the face of the wheel.
    m = bored(.76,1.22,-.12,.12,-.12,.12,1.04)
    yield 'axle',m.apply_transform(rotation_matrix(-pi/2,[0,1,0]))
    yield 'key',block(-.29,.29,-.04,.04,1,1.08)


def coach(d):
    for x in (-1.5,1.5):
        for r,m in wheelset(-d/.48):
            yield r,m.apply_translation([x,.48,0])
    for s in (-1,1):
        z = .62*s
        yield 'chassis',block(-2.35,2.35,.8,1,z-.14,z+.14)
        for x in (-2,0,2):
            yield 'stanchion',block(x-.08,x+.08,1.14,3.35,s-.08,s+.08)
        for i in range(6):
            yield 'lacquer',block(-2.1,2.1,1.16+i*.14,1.29+i*.14,s*.89-.03,s*.89+.03)
        yield 'cantrail',block(-2.3,2.3,3.35,3.52,s-.12,s+.12)
        for j in range(20):
            x = -2+j*.2
            yield 'lattice',block(x,x+.035,2,3.35,s*.89-.03,s*.89+.03)
    for j in range(24):
        x = -2.4+j*.2
        yield 'deck',block(x,x+.2,1,1.14,-1.18,1.18)
        yield 'canopy',block(x,x+.2,3.52,3.67,-1.32,1.32)
    for j in range(5):
        yield 'bench',block(-2+j*.9,-1.56+j*.9,1.14,1.56,-.8,.8)


def inclined(stock):
    for r,m in stock:
        yield r,m.apply_transform(rotation_matrix(GRADE,[0,0,1])).apply_translation([-30,0,0])


def line(t):
    if not 0<=t<=1:
        raise ValueError('travel outside terminal stops')
    for s in (-1,1):
        d = LENGTH/2+s*(t-.5)*(LENGTH-10)
        for r,m in coach(d):
            yield r,m.apply_translation([d,0,s*2])
        yield 'haul',block(d+2.4,LENGTH,1.03,1.11,s*2-.04,s*2+.04)
        for z in (2*s-.88,2*s+.88):
            yield 'track',block(0,LENGTH,-.22,0,z-.1,z+.1)
        yield 'girder',block(0,LENGTH,-1,-.5,s*2-.23,s*2+.23)
    for i in range(96):
        x = (i+.5)*LENGTH/96
        yield 'tracksleeper',block(x-.14,x+.14,-.5,-.22,-3.4,3.4)
    drum = trimesh.creation.cylinder(radius=2,height=.24,sections=64)
    drum.apply_transform(rotation_matrix(pi/2,[1,0,0]))
    yield 'sheave',drum.apply_translation([LENGTH,1.07,0])
    yield 'shaft',block(LENGTH-.16,LENGTH+.16,-.5,.95,-.16,.16)
    yield 'headstock',block(LENGTH-.5,LENGTH+.5,-1,-.5,-2.3,2.3)


def incline(t,base):
    yield from inclined(line(t))
    for s in (-1,1):
        a,b = sorted((s*3.4,s*4.6))
        m = block(-30,30,-.5,-.15,a,b)
        m.vertices[:,1] += (m.vertices[:,0]+30)/4
        yield "stringer",m
        for j in range(100):
            x,y = -30+j*.6,(j+1)*.15
            m = block(x,x+.6,y-.30,y,a,b)
            mask = m.vertices[:,1]<y-.1
            m.vertices[mask,1] += (m.vertices[mask,0]-x)/4
            yield "stair",m
            z = s*4.54
            yield "picket",block(x+.24,x+.36,y,y+1,z-.06,z+.06)
            yield "guard",block(x,x+.6,y+1,y+1.18,z-.08,z+.08)
    for i in range(16):
        x = -29.5+i*59/15
        h = x/4+7.5-1/cos(GRADE)
        m = block(x-.34,x+.34,h-.66,h,-4.6,4.6)
        m.vertices[m.vertices[:,1]>h-.1,1] += (m.vertices[m.vertices[:,1]>h-.1,0]-x)/4
        yield 'bent',m
        for s in (-1,1):
            a,b = sorted((s*3.5,s*4.5))
            m = block(x-.34,x+.34,h,x/4+7,a,b)
            m.vertices[:,1] += (m.vertices[:,0]-x)/4
            yield "stairseat",m
        for z in (-3,3):
            yield 'pile',block(x-.24,x+.24,base,h-.66,z-.24,z+.24)
            for j in range(1,int((h-.66-base)/4)+1):
                y = base+4*j
                yield 'girt',block(x-.14,x+.14,y-.3,y,-2.76,2.76)
        for j in range(int((h-.66-base)/4)):
            for s in (-1,1):
                yield slope('web',x+s*.1-.09,x+s*.1+.09,-2.76,2.76,
                            lambda u,v:base+j*4+(2+s*v*1.8/2.76),.3)


def members(travel=.32):
    yield 'earth',block(-54,54,-7,-6,-9,65)
    for i in range(3):
        for r,m in place(incline(travel,-6-i*15),0,10*i,2*(i%2)):
            yield r,m.apply_translation([0,i*15,0])
        x,y,z = (1-2*(i%2))*36,15*(i+1),10*i+5
        yield 'terrace',block(x-4,x+4,-6,y,z-10,z+5)
        a,b = sorted((x*32/36,x*30/36))
        yield "transfer",block(a,b,y-.6,y,z-9,z+5)
        if i==2:
            yield "approachdeck",block(x-4,x+4,y-.6,y,z+5,30.84)
        for a in (-3,3):
            for b in (-8,3):
                yield 'gatepost',block(x+a-.32,x+a+.32,y,y+5,z+b-.32,z+b+.32)
            yield 'plate',block(x+a-.33,x+a+.33,y+5,y+5.5,z-10,z+5)
        yield from place(sori(8,5,4.99,3,y+5.5),x,z-2.5,1)
    for s,y in ((-1,15),(1,45)):
        for i in range(int(y/3)+2):
            yield 'crag',block(25*s-24+i*.28,25*s+24-i*.28,3*i-6,3*i-3,26+i*.22,65-i*.22)
        for r,m in place(tenshukaku.members(),25*s,46):
            yield r,m.apply_translation([0,y,0])
