"""Tsuru — imagined Hirosaki snow lantern festival. Metres, Y up.
Four folding segments cancel fore/aft travel in pairs below a level bill.
"""
import numpy as np
from . import renritsu
from .hikone_kaidan import journal
from .kigumi import block

SITES = [(20+8*i,6,-26+abs(i)) for i in range(-4,5)]
PITCH = 2.


def lug(a,b,r,d):
    m = journal(a,b,r,.4)
    v = m.vertices
    outside = np.max(abs(v[:,1:]),axis=1)>.39
    heel = outside & (d*v[:,1]>.399)
    v[outside,1:] *= .55
    v[heel,1] = d*.84
    return m


def fork(r=.105):
    yield 'axle',journal(-.42,.42,r)
    for s in (-1,1):
        x = s*.275
        yield 'prong',lug(x-.115,x+.115,r,-1)
        yield 'stud',journal(.47*s-.05,.47*s+.05,.17)


def tongue(r=.105):
    return lug(-.15,.15,r+.005,1)


def segment():
    yield 'throat',tongue()
    yield 'band',block(-.39,.39,.84,1.16,-.22,.22)
    for role,m in fork():
        yield role,m.apply_translation([0,PITCH,0])


def head():
    yield 'throat',tongue()
    yield 'ivory',block(-.44,.44,.84,1.55,-.68,.45)
    yield 'crown',block(-.36,.36,1.55,1.71,-.56,.27)
    bill = block(-.2,.2,-.15,.15,-2.65,-.68)
    bill.vertices[bill.vertices[:,2]<-2,:2] *= .06
    yield 'bill',bill.apply_translation([0,1.16,0])
    for s in (-1,1):
        yield 'eye',journal(.47*s-.03,.47*s+.03,.12).apply_translation([0,1.29,-.34])


def groups():
    for site in SITES:
        for k in range(5):
            yield np.array(site)+[0,k*PITCH,0],head() if k==4 else segment()


def moving():
    for pivot,parts in groups():
        for role,m in parts:
            yield role,m.apply_translation(pivot)


def bird():
    yield from fork()
    yield 'ivory',block(-1,1,-2.48,-.84,-.48,3.5)
    for s in (-1,1):
        x = s*.62
        yield 'ink',block(x-.13,x+.13,-5.55,-2.48,1,1.26)
        yield 'bill',block(x-.25,x+.25,-5.7,-5.55,.1,1.54)
        for j in range(13):
            a = s*(1.11+.22*j)
            m = block(a-.11,a+.11,-.18,.18,0,5.7-.17*j)
            m.vertices[:,1] += -1.85+.21*j-.13*m.vertices[:,2]
            yield 'ink' if j>10 else 'ivory',m.apply_translation([0,0,.24+.075*j])
    for j in range(20):
        yield 'plank',block(-3,3,-6,-5.7,-2+j*.35,-1.65+j*.35)


def members():
    yield from renritsu.members()
    yield 'snow',block(-18,58,-.5,0,-35,-14)
    for x,y,z in SITES:
        for role,m in bird():
            yield role,m.apply_translation([x,y,z])
    for z in (-33,-15):
        for x in range(-16,57,2):
            for role,w,a,b in [('snow',.54,0,.6),('ink',.46,.6,.78),('flame',.38,.78,1.64),
                               ('ink',.59,1.64,1.8),('snow',.56,1.8,1.98),('snow',.29,1.98,2.19)]:
                yield role,block(x-w,x+w,a,b,z-w,z+w)
    yield from moving()
