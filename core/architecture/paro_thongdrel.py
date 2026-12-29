"""Paro dawn unfurling. Imagined Bhutanese festival court, Y up, metres.
The textile uses a non-figurative sun and lotus study, not a sacred replica.
"""
from math import atan2, cos, hypot
from .garan import place, slope
from .woolhall import block, cut_stock


COURSES = ('madder','jade','ochre')


def corbel(p=.1):
    """Three cypress tails, two through drifts and a rising pair of shear stops."""
    for i,role in enumerate(COURSES):
        y = .5*i
        # The square step on each upper face nests into the next soffit.
        zs = [-2,-1-p,-1+p,.65-p,.65+p,1,1.35,2+i]
        yield role,cut_stock([-.42,-p,p,.42],[y,y+.12,y+.5,y+.62],zs,
            lambda a,b,c: not (a==1 and c in (1,3)) and
            (b<2 and not (i and b==0 and c==5) or b==2 and i<2 and c==5))
    for z in (-1,.65):
        yield 'drift',block(-p,p,-.18,1.5,z-p,z+p)


def gallery(y):
    for x in range(-20,21,4):
        yield 'pillar',block(x-.42,x+.42,y-5.84 if y>6 else 0,y-1.5,5.58,6.42)
        for role,m in corbel():
            yield role,m.apply_translation([x,y-1.5,6])
        yield 'red',block(x-.2,x+.2,y+.16,y+2,9.4,9.8)
        if x==20:
            continue
        for h in (.16,1.26,1.79):
            yield 'gold',block(x+.2,x+3.8,y+h,y+h+.21,9.43,9.77)
        for j in range(12):
            a = x+.2+j*.3
            yield ('blue','red','red','blue')[j%4],block(a,a+.298,y+.37,y+1.26,9.48,9.72)
            yield 'gold' if j%3 else 'green',block(a+.05,a+.25,y+.55,y+1.08,9.72,9.8)
            yield 'red',block(a+.04,a+.26,y+1.47,y+1.79,9.5,9.7)
    for i in range(20):
        yield 'board',block(-21,21,y,y+.16,4+.3*i,4.299+.3*i)


def roof(y,w,d):
    # Four mitred planes in courses, with a narrow ridge vent.
    for side in range(4):
        a,b = (w,d) if side%2==0 else (d,w)
        for j in range(2*d-1):
            z = b-j*.5
            count = int(2*(a-j*.5))
            for k in range(count):
                role,m = slope('copper' if j%5 else 'rim',k,k+.998,z-.5,z,
                               lambda x,t:y+.53*(b-t),.18)
                x,_,t = m.vertices.T
                x[:] = (2*x/count-1)*(a-b+t)
                yield from place([(role,m)],0,0,side)
    yield 'rim',block(d-w-.5,w-d+.5,y+.53*(d-.5),y+.53*(d-.5)+.45,-.5,.5)


def range_hall(n):
    for level in range(n):
        y = 6*(level+1)
        yield from gallery(y)
        for x in range(-20,21,4):
            yield 'post',block(x-.4,x+.4,y-5.84 if level else 0,y-.6,-6.4,-5.6)
            yield 'tie',block(x-.32,x+.32,y-.6,y,-7,4)
        for s in (-1,1):
            yield 'plaster',block(21*s-.4,21*s+.4,y-6,y,-7,4)
        yield 'plaster',block(-20.6,20.6,y-6,y,-7,-6.5)
        for x in (17.2,18.8):
            yield slope("string",x-.12,x+.12,-5.075,1.8,
                        lambda x,z:y-6-.25+.24*(z+5.075)/.275,.25)
        for j in range(40):
            z = -7+j*.275
            stair = 7<=j<32
            yield 'board',block(-21,17 if stair else 21,y,y+.16,z,z+.274)
            if stair:
                h = y-6+.16+.24*(j-6)
                yield 'tread',block(17,19,h-.16,h,z,z+.275)
                yield 'board',block(19,21,y,y+.16,z,z+.274)
    for x in range(-20,21,4):
        for z in (-6,6):
            yield 'attic',block(x-.32,x+.32,y+.16,y+3,z-.32,z+.32)
        yield 'tie',block(x-.25,x+.25,y+3,y+3.55,-12,12)
        yield 'king',block(x-.25,x+.25,y+3.55,y+3.55+.53*min(11.5,23.75-abs(x)),-.25,.25)
    yield from roof(y+3.55,24,12)


def textile():
    for i in range(-24,25):
        for j in range(-28,29):
            border = min(24-abs(i),28-abs(j))
            r,t = hypot(i,j),atan2(j,i)
            if border<4:
                role = ('gold','red','green','gold')[border]
            elif r<6:
                role = 'gold'
            elif r<11+4*cos(12*t):
                role = 'red'
            elif r<17+3*cos(12*t):
                role = 'gold'
            else:
                role = 'blue'
            yield role,block(i*.6-.3,i*.6+.299,21+j*.6-.3,21+j*.6+.299,10.5,10.58)
    for y in (3.7,38.3):
        yield 'roller',block(-16,16,y-.21,y+.21,10.3,10.78)
    for x in (-16,16):
        yield 'fork',block(x-.24,x+.24,38.51,39,5.6,11)


def members():
    yield 'court',block(-52,52,-1,0,-36,41)
    yield from place(range_hall(6),0,28,2)
    yield from place(textile(),0,28,2)
    for s in (-1,1):
        yield from place(range_hall(3),s*37,-9,2-s)
    for i in range(6):
        a = 9-i*.4
        yield 'red' if i%2 else 'gold',block(-a,a,i*.23,(i+1)*.23,-a,a)
