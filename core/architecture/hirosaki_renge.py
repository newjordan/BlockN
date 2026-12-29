"""Renge — imagined articulated lotus tōrō at Hirosaki. Y up; metres."""
import numpy as np
from . import renritsu
from .aizu_hasu import lug
from .hikone_kaidan import journal
from .kigumi import block

SITES = [(20+17*i,5,-24) for i in range(-3,4)]+[(20+17*i,5,-41) for i in (-2,-1,1,2)]
PITCH = 2.8


def axes():
    for p in SITES:
        for k in range(8):
            c,s = np.cos(k*np.pi/4),np.sin(k*np.pi/4)
            frame = np.array([[c,0,s],[0,1,0],[-s,0,c]])
            yield p+2.25*frame[:,2],frame


def comb(r=.094):
    yield 'peg',journal(-.67,.67,r)
    for s in (-1,1):
        yield 'capnut',journal(.72*s-.05,.72*s+.05,.149)
    for i in range(-2,3):
        up = i%2
        yield ('tongue' if up else 'fork'),lug(.26*i,.124,r+.005*up,.17,.49,2*up-1)


def panel(tip):
    # Folded washi halves meet the keel; battens follow the changing dihedral.
    h = 2.95 if tip else PITCH-.49
    yield 'shoe',block(-.65,.65,.49,.63,-.17,.17)
    if not tip:
        yield 'shoe',block(-.65,.65,h-.14,h,-.17,.17)
        h -= .14
    for j in range(10):
        for role,a,b,d in [('gold',-.03,.03,.052),('rib',-1,-.93,.046),('rib',.93,1,.046),
                           ('rose' if tip else 'cream',-.93,-.03,.015),('rose' if tip else 'cream',.03,.93,.015)]:
            m = block(a,b,j,j+1,-d,d)
            x,y,z = m.vertices.T
            t = y/10
            width = .65+(.16 if tip else .11)*np.sin(np.pi*t)-(.58*t**2 if tip else 0)
            z += (.21*abs(x)-.09)*np.sin(np.pi*t)
            x *= width
            y[:] = .63+t*(h-.63)
            yield role,m


def segment(tip):
    for role,m in comb():
        if role=='tongue':
            yield role,m
    yield from panel(tip)
    if not tip:
        for role,m in comb():
            if role!='tongue':
                yield role,m.apply_translation([0,PITCH,0])


def orient(stream,p,f):
    for role,m in stream:
        m.vertices[:] = m.vertices@f.T+p
        yield role,m


def moving():
    for p,f in axes():
        for tip in (False,True):
            yield from orient(segment(tip),p+[0,tip*PITCH,0],f)


def tower():
    for w,a,b in [(2.8,0,.52),(2.53,.52,.9),(1.85,.9,2.9),(2.4,2.9,3.22),(2.87,3.22,3.61)]:
        yield 'snow',block(-w,w,a,b,-w,w)
    for j in range(19):
        x = -2.85+.3*j
        yield 'cedar',block(x,x+.30,3.61,3.89,-2.85,2.85)
    for j in range(6):
        y = 3.89+j*.87
        yield 'ink',block(-1,1,y,y+.11,-1,1)
        yield 'fire',block(-.84,.84,y+.11,y+.87,-.84,.84)
        for a in (-.91,.91):
            for b in (-.91,.91):
                yield 'lacquer',block(a-.07,a+.07,y+.11,y+.87,b-.07,b+.07)
    for i in range(5):
        w = 1.23-.22*i
        yield 'snow',block(-w,w,9.11+.17*i,9.28+.17*i,-w,w)


def members():
    yield from renritsu.members()
    yield 'field',block(-41,81,-.35,0,-52,-14)
    for x,_,z in SITES:
        yield from orient(tower(),[x,0,z],np.eye(3))
    for p,f in axes():
        yield from orient(((r,m) for r,m in comb() if r!='tongue'),p,f)
        yield from orient([('seat',block(-.65,.65,-1.11,-.49,-.24,.24))],p,f)
    yield from moving()
