"""Awa tide shrine study: three whirlpool walks around open tide wells."""
from math import tau, tan, sin, cos
from .aizu_spiral import eaves
from .hida_school import rotation, sector
from .kigumi import block
from .woolhall import cut_stock

TURN = tau/12
R, W = 9, .24
D, H = R*tan(TURN/2), W/sin(TURN)
STEP = tau/120


def reciprocal():
    """Tangent chord. Positive end receives the next chord on its upper face.

    Both shoulders follow the actual edges of the neighbour, not square cuts.
    In the chord frame the next radial coordinate is x cos A + z sin A.
    """
    m = cut_stock([R-W,R+W],[-.8,-.4,0],[-3.75,-D-H,-D+H,D-H,D+H,3.75],
                  lambda i,j,k: (j,k) not in ((0,1),(1,3)))
    for p in m.vertices:
        if abs(p[2]) < 3.7:
            p[2] -= (1 if p[2]>0 else -1)*(p[0]-R)/tan(TURN)
    return m


def ring():
    beam = reciprocal()
    for i in range(12):
        yield beam.copy().apply_transform(rotation(i*TURN))


def helix(levels):
    for i in range(120*levels):
        a,b = i*STEP,(i+1)*STEP
        h = i*.05+.39
        for role,r,t,y,d in [('walk',11,15,-.18,.18),('runner',11.3,11.6,-.57,.39),
                             ('runner',14.4,14.7,-.57,.39),('rail',14.7,14.88,1,.14),
                             ('rail',14.72,14.86,.4,.1),('rail',11.1,11.26,1,.14)]:
            if r==11.1 and i%120 in (0,1,2):
                continue
            m = sector(r,t,h+y,d,a,b)
            for p in m.vertices:
                p[1] += .05*(p[2]*cos(a)-p[0]*sin(a))/(sin(STEP)*(p[0]**2+p[2]**2)**.5)
            yield role,m
        for r in (11.2,14.8):
            if r>14 or i%120>=3:
                yield 'pale',sector(r-.06,r+.06,h,1,a,a+.009)
        if i%5==0:
            yield 'bearer',sector(10.5,15.6,h-.93,.36,a-.012,a+.012)
            yield 'lamp',sector(14.6,15,h+1.14,.65,a-.014,a+.014)


def sanctuary(levels):
    yield from helix(levels)
    top = levels*6
    for i in range(120):
        a = i*STEP
        yield "board",sector(11,15,-.42,.18,a,a+STEP)
        if i<3:
            yield "tread",sector(11,15,top+.21,.18,a,a+STEP)
    for i in range(24):
        a = i*TURN/2
        for r in (8.2,10.62,15.36):
            yield 'ishi',sector(r-.49,r+.49,-4,.8,a-.03,a+.03)
            yield 'post',sector(r-.21,r+.21,-3.2,top+7.2 if r<15 else top+3.3,a-.014,a+.014)
        for j in range(levels+1):
            h = j*6
            yield 'nuki',sector(7.5,10.94,h-1.32,.52,a-.019,a+.019)
            yield 'joist',sector(6.8,11,h,.25,a-.016,a+.016)
            for k in range(6):
                q = a+k*TURN/12
                yield 'board',sector(7,11,h+.25,.14,q,q+TURN/12)
                yield 'renji',sector(7.1,7.2,h+.39,1,q,q+.013)
            yield 'sill',sector(7,7.3,h+1.39,.14,a,a+TURN/2)
            if i not in (0,23):
                for k in range(10):
                    q = a+k*TURN/20
                    yield 'paper',sector(10.25,10.31,h+.39,2.79,q,q+TURN/20)
                    yield 'lattice',sector(10.31,10.39,h+.39,2.79,q,q+.006)
            yield 'bracket',sector(6.6,10.88,h+3.18,.38,a-.019,a+.019)
            yield 'masu',sector(7.2,8,h+3.56,.44,a-.026,a+.026)
    for j in range(levels+1):
        for i,m in enumerate(ring()):
            yield ('chord' if i%2 else 'lap'),m.apply_translation([0,j*6,0])
        yield from eaves(6.3,10.95,6*j+4.66,-.26,120)
    yield from eaves(5,16.5,top+8,-.38,240)
    for i in range(48):
        a,b = i*tau/48,(i+1)*tau/48
        yield 'gold',sector(5,5.35,top+8,.35,a,b)
        yield 'strut',sector(5.25,8.36,top+7.54,.2,a,a+.023,-1.2)
        yield 'fascia',sector(16.3,16.5,top+3.22,.42,a,b)


def members():
    for x,n in [(-38,3),(0,6),(38,3)]:
        for role,m in sanctuary(n):
            yield role,m.apply_translation([x,0,0])
    for x in (-19,19):
        for z in (-1.8,0,1.8):
            yield 'nuki',block(x-4.4,x+4.4, -1.02,-.42,z-.17,z+.17)
        for i in range(32):
            yield 'board',block(x-4+i/4,x-3.75+i/4, -.42,-.24,-2,2)
