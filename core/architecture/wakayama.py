"""Wakayama-inspired high pilgrimage court. Invented fan stairs, metres Y up."""
from math import pi, sin, cos
import numpy as np
from . import kondo, tahoto
from .kigumi import block, solid, _U, _V, _W
from .stave import _round_stock as rod

N = 81
ARC = pi/N
DECK = N*.18


def carriage(h):
    """Slide the broad foot radially through two pairs of inward leaning jaws."""
    seat = h-.54
    for x in (9,13):
        yield 'stem',block(x-.23,x+.23,-.6,seat,-.16,.16)
        for side in (-1,1):
            m = block(x-.23,x+.23,seat,seat+.36,-.16,.16)
            inner = _W == (side<0)
            m.vertices[inner,2] = side*(.105-.035*_V[inner])
            yield 'fork',m
    yield 'shoe',solid(np.column_stack((8+6*_U,seat+.36*_V,(_W*2-1)*(.105-.035*_V))))
    a = (_W-.5)*ARC
    r = 8+6*_U
    yield 'fanstep',solid(np.column_stack((r*np.cos(a),h-.18+.18*_V,r*np.sin(a))))


def flight(side):
    for i in range(N):
        a = (i+.5)*ARC
        h = (i+1)*.18
        for role,m in carriage(h):
            x,z = m.vertices[:,[0,2]].T.copy()
            m.vertices[:,0] = side*(15+x*cos(a)+z*sin(a))
            m.vertices[:,2] = -17-x*sin(a)+z*cos(a)
            if side<0:
                m.invert()
            yield role,m
        for radius in (8.16,13.84):
            def point(t,y):
                return (side*(15+radius*cos(t)),y,-17-radius*sin(t))
            yield 'picket',rod(point(a,h),point(a,h+1.14),.065)
            for y in (.48,1.14):
                yield 'rail',rod(point(i*ARC,h+y-.09),point((i+1)*ARC,h+y+.09),.065)
            if i%5==0:
                yield 'giboshi',rod(point(a,h+1.2),point(a,h+1.38),.105)


def stage():
    for x in range(-48,49,4):
        for z in range(-16,17,4):
            yield 'ishi',block(x-.68,x+.68,-.6,0,z-.68,z+.68)
            yield 'pier',block(x-.38,x+.38,0,DECK-1.6,z-.38,z+.38)
            if x<48:
                for y in (4,9):
                    yield 'nuki',block(x+.38,x+3.62,y,y+.38,z-.18,z+.18)
                yield 'brace',rod((x+.38,4.38,z),(x+3.62,9,z),.15)
            if z<16:
                for y in (4,9):
                    yield 'nuki',block(x-.18,x+.18,y,y+.38,z+.38,z+3.62)
        yield 'bearer',block(x-.4,x+.4,DECK-1.6,DECK-.8,-17,17)
    for j in range(-16,17):
        yield 'joist',block(-49,49,DECK-.8,DECK-.2,j-.16,j+.16)
    for i in range(-98,98):
        yield 'board',block(i*.5,i*.5+.499,DECK-.2,DECK,-17,17)
    for s in (-1,1):
        for j in range(8,50):
            yield 'picket',rod((s*(j-.1),DECK,-16.8),(s*(j-.1),DECK+1.2,-16.8),.09)
        for y in (.5,1.2):
            yield 'rail',rod((s*7.9,DECK+y,-16.8),(s*49,DECK+y,-16.8),.09)


def members():
    yield 'court',block(-52,52,-.8,-.6,-35,20)
    yield from stage()
    for s in (-1,1):
        yield from flight(s)
        yield 'approach',block(min(s*23,s*29),max(s*23,s*29),-.6,0,-17,-12)
        for role,m in tahoto.tower():
            yield role,m.apply_translation([s*35,DECK,0])
    for role,m in kondo.members():
        yield role,m.apply_translation([0,DECK,0])
