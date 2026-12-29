"""Noto Kiriko — imagined night procession, shoulder-height floats. Metres, Y up."""
from math import pi, cos, sin
import trimesh
from .woolhall import block, cut_stock

BAYS = range(-42,43,14)


def litter(p=.075):
    """Two continuous carrying poles, two upper crossbars and four square pegs."""
    def grid(end):
        return [-end,-2.3,-2-p,-2+p,-1.7,1.7,2-p,2+p,2.3,end]
    for s in (-1,1):
        z = 2*s
        def keep(i,j,k):
            if i in (2,6) and k==1:
                return False
            return j==0 or i in (0,4,8)
        m = cut_stock(grid(6),[-.3,0,.3],[z-.3,z-p,z+p,z+.3],keep)
        yield 'lead' if s<0 else 'pole',m
    for s in (-1,1):
        x = 2*s
        yield 'cross',cut_stock([x-.3,x-p,x+p,x+.3],[-.3,0,.3],grid(3.3),
                                 lambda i,j,k: keep(k,1-j,i))
    for x in (-2,2):
        for z in (-2,2):
            yield 'peg',block(x-p,x+p,-.4,.3,z-p,z+p)


def face(index):
    # Three translucent-looking inscriptions: mountain, river and sun.
    for register in range(3):
        h = 3+register*5
        for j in range(20):
            y = h+j*.25
            for i in range(14):
                x = -1.75+.25*i
                dye = ('sun','ivory','cyan','vermilion')[(index+register)%4]
                if i in (0,13) or j in (0,19):
                    dye = 'vermilion' if (i+j)%2 else 'gold'
                yield dye,block(x,x+.25,y,y+.25,-1.81,-1.77)
            yield 'rib',block(-1.75,1.75,y,y+.035,-1.77,-1.69)
        for x in (-1,0,1):
            if register==2 and not x:
                continue
            low = .8 if register!=1 else .7+.23*(x+1)
            high = 3.3 if not register and x else 4.2
            yield 'ink',block(x-.13,x+.13,h+low,h+high,-1.87,-1.81)
        for dy in ((.8,),(),(.8,2.38,3.94))[register]:
            yield 'ink',block(-.87,.87,h+dy,h+dy+.26,-1.87,-1.81)
    for j in range(60):
        y = 3+j*.25
        for x in (-1.73,1.73):
            yield 'rib',block(x-.02,x+.02,y+.035,y+.25,-1.77,-1.69)
    for y in (2.8,7.9,12.9,18):
        yield 'gold',block(-1.75,1.75,y,y+.2,-1.95,-1.87)
    # Four flared quadrants meet along the hips; stepped courses turn up at corners.
    for i in range(16):
        for j in range(24):
            tile = block(j/12-1,(j+1)/12-1,0,.15,i/16,(i+1)/16)
            for v in tile.vertices:
                u,h,t = v
                r = .22+3.58*t
                v[:] = u*r,21.4+h-2.9*t+.7*t*t*(1+u*u),-r
            tile.invert()
            yield 'kawara',tile
    for x in (3,):
        yield 'gold',block(x-.07,x+.07,16,20.0,-3.07,-2.93)
        for j in range(14):
            a = pi*j/7
            u,v = x+.16*cos(a),-3+.16*sin(a)
            yield 'vermilion',block(u-.03,u+.03,14.5+.2*cos(3*a),16,v-.03,v+.03)


def float_frame(index):
    yield from litter()
    for i in range(26):
        x = -3.25+i*.25
        yield 'board',block(x,x+.25,.3,.55,-3.25,3.25)
    for x in (-2,2):
        for z in (-2,2):
            yield 'nuki',block(x-.25,x+.25,.55,19.35,z-.25,z+.25)
    for z in (-2,2):
        yield "nuki",block(-2.25,2.25,19.35,19.85,z-.16,z+.16)
    yield "nuki",block(-.2,.2,19.85,20.17,-2.1,2.1)
    for d in range(4):
        turn = trimesh.transformations.rotation_matrix(d*pi/2,[0,1,0])
        for role,m in face(index+d):
            yield role,m.apply_transform(turn)
        for y in (1.4,2.65,18.2,18.95):
            yield 'sill',block(-1.75,1.75,y,y+.35,-2.2,-1.8).apply_transform(turn)
    yield 'gold',block(-.22,.22,20.17,22,-.22,.22)
    yield 'gold',trimesh.creation.icosphere(subdivisions=2,radius=.61).apply_translation([0,22,0])


def members():
    for i in range(252):
        x = -63+i*.5
        yield 'approach',block(x,x+.5,-.25,0,-15,15)
        for s in (-1,1):
            for j in range(6):
                z = s*(9.5+j)
                h = .48*(j+1)
                yield 'tread',block(x,x+.5,0,h,z-.5,z+.5)
                if i%8 not in (0,1):
                    yield 'seat',block(x,x+.5,h,h+.35,z-.32,z+.32)
    for i,x in enumerate(BAYS):
        for r,m in float_frame(i):
            yield r,m.apply_translation([x,1.9,0])
