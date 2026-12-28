"""Rinzōden — three revolving scripture banks under nested octagonal eaves."""
from math import pi
from trimesh.transformations import rotation_matrix
from .kaidanin import fan
from .kigumi import block, mitesaki, wedged_bent
from .kyozo import cabinet_face, turn
from .uto import bored
from .yumedono import drum, sector, SPLAY


def socket(h):
    """Fork cheeks mitred round the spindle; continuous tapered oak key."""
    for role,w,end,lo,hi in [('fork',.3,1.6,-.3,-.13),('fork',.3,1.6,.13,.3),
                             ('spoke',.23,3.75,-.13,.13)]:
        m = bored(-w,w,-.5,end-1.2,lo,hi,0)
        m.apply_transform(rotation_matrix(-pi/2,[1,0,0]))
        v = m.vertices
        hole = abs(v[:,0])<.05
        v[hole,0] *= 2+v[hole,1]
        if role=='fork':
            v[~hole,0] *= (1.2-v[~hole,2])*SPLAY/w
        yield role,m.apply_translation([0,h,-1.2])
    for s in (-1,1):
        cheek = sector(.7,1.6,h-.13,h+.13)
        v = cheek.vertices
        v[v[:,0]*s<0,0] = s*.23
        yield 'jaw',cheek
    key = block(-.04,.04,-.42,.45,-.04,.04)
    key.vertices[:,0] *= 2+key.vertices[:,1]
    yield 'oakkey',key.apply_translation([0,h,-1.2])


def stack():
    for level in range(3):
        y = 5.6*level
        for role,m in cabinet_face():
            if role!='spoke':
                yield role,m.apply_translation([0,y,0])
        for seat in (1.63,6.28):
            yield from socket(y+seat)


def rotor(angle=0):
    yield from turn([('spindle',drum(.7,.7,18.9))],angle)
    for i in range(8):
        yield from turn(stack(),angle+i*pi/4)


def gallery():
    for level,r in enumerate((13,11,9)):
        y = level*5.6
        span = r*SPLAY-.95
        for k in range(level+1):
            base = 5.6*k
            yield from wedged_bent(span,-r,base,base+(4 if k==level else 5.1))
            if k<level:
                yield 'girt',sector(r-.22,r+.22,base+5.1,base+5.48)
        for x in (-span,span):
            yield from mitesaki(x,y+4,-r,-1)
        for i in range(32):
            yield 'board',sector(5.65,r+.4,y-.12,y,i/16-1,(i+1)/16-1)
        for i in range(24):
            u = (i-11.5)/12
            yield 'picket',sector(5.7,5.79,y,y+.94,u-.012,u+.012)
        yield 'rail',sector(5.66,5.83,y+.94,y+1.06)
        for s in (-1,1):
            a,b = sorted((s*.32,s*.42))
            if level:
                yield 'joist',sector(5.65,8.78,y-.5,y-.12,a,b)
                yield 'pier',sector(6,6.45,y-5.6,y-.5,a,b)
        inner = r-1.78 if level<2 else 1
        outer = r+4
        rise = 2.9 if level<2 else 9
        for seat in (r,r+1.8):
            top = y+6.2+rise*((outer-seat)/(outer-inner))**2
            yield 'plate',sector(seat-.21,seat+.21,y+5.8,top)
        yield from fan(inner,outer,y+6.2,rise,16,34,'kawara')
        yield 'fascia',sector(outer-.08,outer,y+5.96,y+6.52)
    # High tie and lantern framing above the upper journal.
    yield 'bearing',sector(.78,1.1,18.35,18.85)
    yield 'needle',sector(1.1,8.79,18.35,18.85,-.32,.32)
    for r in (1.3,4,7):
        h = 17.4+9*((13-r)/12)**2
        yield 'prop',sector(r-.1,r+.1,18.85,h-.32,-.25,.25)
        yield 'purlin',sector(r-.14,r+.14,h-.32,h)


def members(angle=0):
    yield from rotor(angle)
    yield 'thrust',drum(1.16,-.12,.7)
    yield 'relic',drum(1,25.8,27)
    yield 'spire',drum(.18,27,34)
    for i in range(9):
        yield 'gilt',drum(1.42-.12*i,27.4+i*.6,27.58+i*.6)
    for i in range(8):
        yield from turn(gallery(),i*pi/4)
        for j in range(18):
            y = -.12-.44*(j+1)
            for k in range(7):
                yield from turn([('ishi',sector(.1,15+j*.4,y,y+.44,2*k/7-1,2*(k+1)/7-1))],i*pi/4)
