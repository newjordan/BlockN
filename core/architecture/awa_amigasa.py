"""Amigasa — speculative Tokushima festival gimbals. Y up, metres."""
import numpy as np
from . import renritsu
from .hida_sandan import saddle
from .hikone_kaidan import journal
from .kigumi import block

SITES = [(20+12*i,9+3*k,-47+14*k) for k in range(2) for i in range(-3,4)]


def split(span,r):
    # Extend just the square stock's end faces, leaving the bore circular.
    for role,m in list(saddle(r+.006))[:2]:
        v = m.vertices[:,2]
        v[np.isclose(abs(v),.5)] *= 2*span
        yield role,m


def hoop(r=.18):
    for s in (-1,1):
        x = 2.2*s
        yield 'stile',block(x-.4,x+.4,-.5,.5,-2.6,2.6)
        yield 'pivot',journal(*sorted((s*2.6,s*3.95)),r)
        yield 'keeper',journal(3.76*s-.09,3.76*s+.09,r,.295)
        for role,m in split(1.8,r):
            m.vertices[:] = m.vertices[:,[2,1,0]]*[-1,1,1]+[0,0,x]
            yield role,m
        for d in (-1,1):
            u = 1.62*d
            yield 'binding',block(u-.08,u+.08,-.6,.6,x-.48,x-.4)
            yield 'binding',block(u-.08,u+.08,-.6,.6,x+.4,x+.48)
            for y in (-.55,.55):
                yield 'binding',block(u-.08,u+.08,y-.05,y+.05,x-.4,x+.4)


def crown(r=.18):
    yield 'yoke',block(-.32,.32,-.32,.32,-1.72,1.72)
    for s in (-1,1):
        for role,m in [('pin',journal(*sorted((1.72*s,2.96*s)),r)),
                       ('stop',journal(2.77*s-.1,2.77*s+.1,r,.29))]:
            m.vertices[:] = m.vertices[:,[1,2,0]]
            yield role,m
    yield 'stem',block(-.21,.21,.32,5.32,-.21,.21)
    yield 'crest',block(-.21,.21,5.32,5.56,-3.6,3.6)
    # Folded elliptical straw shell. Alternate over/under courses in relief.
    for s in (-1,1):
        for i in range(12):
            for j in range(28):
                lift = .024*((i+j)%2)
                m = block(i/12,(i+1)/12,lift,lift+.11,(j-14)/14,(j-13)/14)
                u,y,z = m.vertices.T.copy()
                m.vertices[:,0] = s*(.21+u*(2.08-1.81*z*z))
                m.vertices[:,1] = y+5.4-u*(2.82-2.4*z*z)
                m.vertices[:,2] = 3.6*z
                if s<0:
                    m.invert()
                role = 'indigo' if i in (9,11) else 'straw' if lift else 'amber'
                yield 'silk' if j in (5,22) else role,m


def stand(h,r=.18):
    for s in (-1,1):
        x = s*3.2
        yield 'ishi',block(x-.8,x+.8,0,.6,-.8,.8)
        yield 'lacquer',block(x-.4,x+.4,.6,h-.5,-.5,.5)
        for role,m in split(.5,r):
            yield role,m.apply_translation((x,h,0))
        for i in range(7):
            y = h-1.2-i*.42
            yield 'gilt',block(x-.45,x+.45,y,y+.12,-.55,.55)
    yield 'lintel',block(-4,4,h-4.5,h-4,-.34,.34)
    for i in range(18):
        x = (i-9)*.3
        yield 'indigo' if i%3 else 'silk',block(x,x+.29,h-6-.6*np.cos(i*.72),h-4.5,-.08,.08)


def moving():
    for p in SITES:
        for assembly in (hoop,crown):
            for role,m in assembly():
                yield role,m.apply_translation(p)


def members():
    yield from renritsu.members()
    yield 'street',block(-24,64,-.4,0,-55,-8)
    for x,h,z in SITES:
        for role,m in stand(h):
            yield role,m.apply_translation((x,0,z))
    yield from moving()
