"""Otaru Mugi — imagined canal exchange with endless grain scoops. Y up, m."""
from math import pi, cos, sin
from trimesh.creation import cylinder
from trimesh.transformations import rotation_matrix
from .chichibu import roof, place, SIGNS
from .echigo_toro import seats
from .woolhall import block, cut_stock

QUAYS = (-44,-22,0,22,44)
R = 1.6
LOOP = 32+2*pi*R


def pose(d):
    """Arc length to scoop pivot and unwrapped attitude, mouth leading."""
    turns,d = divmod(d,LOOP)
    a = 2*pi*turns
    if d<16:
        return R,3+d,a
    if d<16+pi*R:
        b = (d-16)/R
        return R*cos(b),19+R*sin(b),a+b
    if d<32+pi*R:
        return -R,35+pi*R-d,a+pi
    b = (d-32-pi*R)/R
    return -R*cos(b),3-R*sin(b),a+pi+b


def scoop():
    yield 'back',block(0,.09,-.55,.55,-.78,.78)
    yield 'sole',block(.09,.84,-.55,-.44,-.78,.78)
    for s in SIGNS:
        yield 'brass',block(.09,.84,-.44,.55,.72*s-.06,.72*s+.06)
    yield 'lip',block(.74,.84,-.44,.4,-.66,.66)


def head():
    """Twin converging pins lock each shouldered upright into one deep lintel."""
    xs = [-4]
    y = [18.4,18.91,19.09,19.6]
    z = [-.48,-.24,.24,.48]
    for s in SIGNS:
        x = 3*s
        local = [x+d for d in (-.41,-.26,-.12,.12,.26,.41)]
        xs.extend(local)
        yield 'post',cut_stock([x-.5,x-.41,x-.26,x-.12,x+.12,x+.26,x+.41,x+.5],
            [0]+y+[20],[-.5,-.24,.24,.5],lambda i,j,k: j==0 or
            k==1 and 1<=i<=5 and not (j==2 and i in (2,4)))
        for t in SIGNS:
            yield 'pin',block(x+.19*t-.07,x+.19*t+.07,18.91,19.09,-.7,.7)
    yield 'lintel',cut_stock(xs+[4],y,z,lambda i,j,k: not
        (1<=i%6<=5 and (k==1 or j==1 and i%6 in (2,4))))


def pinned(skew=.08):
    for r,m in head():
        for v in m.vertices:
            if v[1] in (18.91,19.09):
                v[1] += skew*v[2]*(1 if abs(v[0])<3 else -1)
        yield r,m


def tower():
    for s in SIGNS:
        z = 2*s
        yield from place(pinned(),0,z)
        yield 'sill',block(-3.6,3.6,2.6,3.4,z-.3,z+.3)
        for x in (-3,3):
            yield 'red',block(x-.46,x+.46,20,22,z-.46,z+.46)
            for j in range(4):
                w = .52+.21*j
                yield 'gold',block(x-w,x+w,21+.25*j,21.25+.25*j,z-.5,z+.5)
            yield 'plate',block(x-.42,x+.42,22,22.4,min(0,6*s),max(0,6*s))
            for h in (6,10,14,17):
                yield 'red',block(x-.34,x+.34,h,h+.36,min(0,z),max(0,z))
                for i in range(8):
                    u = x
                    yield 'amber',block(u-.11,u+.11,h-.68,h,z/2-.95+i*.25,z/2-.76+i*.25)
    for s in SIGNS:
        yield 'belt',block(*sorted((R*s,(R-.08)*s)),3,19,-.69,.69)
        for i in range(32):
            m = block(R-.08,R,0,1,-.69,.69)
            for v in m.vertices:
                b = (i+v[1])*pi/32
                v[0],v[1] = v[0]*cos(b),11+s*(8+v[0]*sin(b))
            if s<0:
                m.invert()
            yield 'belt',m
    for h in (3,19):
        yield 'hub',cylinder(.32,.66,sections=48).apply_translation([0,h,-1.19])
        yield 'hub',cylinder(.32,.66,sections=48).apply_translation([0,h,1.19])
        yield 'drum',cylinder(R-.08,1.72,sections=64).apply_translation([0,h,0])
    for x in (-3,3):
        yield from seats(x,x,5,22.7,4,16,22.4)
    yield from roof(5,6,22.7,4,16,24)


def bay():
    for i in range(40):
        z = .3*i-6
        yield 'board',block(-9,9,-.22,0,z,z+.3)
    for s in SIGNS:
        for x in (4*s,8*s):
            for z in (-5,-2.5,0,2.5,5):
                yield 'post',block(x-.24,x+.24,0,9,z-.24,z+.24)
            for h in (4,8.5):
                yield 'nuki',block(x-.18,x+.18,h,h+.34,-6,6)
            yield 'plate',block(x-.28,x+.28,9,9.4,-6,6)
            yield from seats(x,x,10,9.7,6,20,9.4)
        for i in range(24):
            z = .5*i-6
            yield 'plaster',block(8.6*s-.14,8.6*s+.14,0,6,z,z+.5)
            yield 'amber',block(8.6*s-.1,8.6*s+.1,6,9,z,z+.5)
            yield 'renji',block(8.6*s-.17,8.6*s+.17,6,9,z,z+.08)
        for j in range(3):
            for k in range(6):
                x,z = (1.85+2*j)*s,2*k-5
                for h in range(2+(j+k)%3):
                    y = 1.2*h
                    yield 'crate',block(x-.78,x+.78,y,y+1.2,z-.81,z+.81)
                    for t in SIGNS:
                        yield 'band',cut_stock([x-.8,x-.78,x+.78,x+.8],[y+.6+.43*t,y+.69+.43*t],
                                               [z-.83,z-.81,z+.81,z+.83],lambda a,b,c: a!=1 or c!=1)
    yield from roof(10,6,9.7,6,20,32)


def members():
    yield 'canal',block(-59,59,-3,-2,-24,-6)
    for i,x in enumerate(QUAYS):
        yield 'ishi',block(x-11,x+11,-4,-.22,-6,30+12*(i%2))
        for j in range(44):
            u = x-11+.5*j
            yield 'board',block(u,u+.5,-.22,0,-6,6)
            yield 'sangi',block(u,u+.5,-2.4,0,-6.4,-6)
        yield from place(tower(),x,0)
        for j in range(2+i%2):
            yield from place(bay(),x,12+12*j)
    yield from moving()


def moving():
    for x in QUAYS:
        for j in range(24):
            u,h,a = pose(j*LOOP/24)
            for r,m in scoop():
                m.apply_transform(rotation_matrix(a,[0,0,1]))
                yield r,m.apply_translation([x+u,h,0])
