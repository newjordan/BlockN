"""Nikkō-inspired mountain court. Y up, ascent from negative Z, metres."""
import numpy as np
from math import cos, sin, pi

from . import kondo, sanmon
from .garan import gallery, place
from .kigumi import block, mitesaki, splice, wedged_bent

AXES = (-7.5, -2.5, 2.5, 7.5)


def chrysanthemum(x, y, z):
    """Two staggered whorls of faceted relief petals on a lacquer ground."""
    for tier in range(2):
        for i in range(16):
            angle = (i+tier*.5)*pi/8
            p = block(-1, 1, 0, 1, 0, 1)
            u, v, w = p.vertices.copy().T
            r = .09+(.46-.16*tier)*v
            t = u*r*(.18-.07*w)
            p.vertices[:] = list(zip(x+r*cos(angle)-t*sin(angle),
                                     y+r*sin(angle)+t*cos(angle), z-.07*(tier+w)))
            yield 'gold' if tier else 'leaf', p
    yield 'boss', block(x-.1,x+.1,y-.1,y+.1,z-.19,z)


def ranma(y):
    for x in (-5,0,5):
        yield 'lacquer', block(x-2.1,x+2.1,y-1.38,y,-5.21,-4.79)
        for side in (-1,1):
            h = y-.69+.63*side
            yield 'gold', block(x-2.1,x+2.1,h-.06,h+.06,-5.28,-5.21)
        for dx in (-1.35,0,1.35):
            yield from chrysanthemum(x+dx,y-.69,-5.21)


def crown():
    """Swept karahafu: separate curved barge, field and copper roof strips."""
    for i in range(48):
        a = -4.8+i*.2
        for role,z,d,b,t in [('gable',-10.7,-10.45,None,0),
                             ('gold',-10.86,-10.7,-.27,0),
                             ('cap',-11,-6.8,0,.2),
                             ('taruki',-10.45,-6.8,-.24,0)]:
            m = block(a,a+.2,0,1,z,d)
            x,u,_ = m.vertices.copy().T
            h = 18.65+1.54*(1+np.cos(pi*x/4.8))
            m.vertices[:,1] = (18.56 if b is None else h+b)*(1-u)+(h+t)*u
            yield role,m
    for x in (-2.5,2.5):
        yield 'outrigger', block(x-.17,x+.17,18.2,18.56,-10.7,-5)
        prop = block(x-.12,x+.12,18.56,20,-10.4,-10.16)
        top = prop.vertices[:,1] > 19
        u = prop.vertices[top,0]
        prop.vertices[top,1] = np.interp(u,np.linspace(-4.8,4.8,49),
                                        18.41+1.54*(1+np.cos(np.linspace(-pi,pi,49))))
        yield 'strut', prop
    yield from chrysanthemum(0,19.94,-10.7)


def gate(*, open_lower=False):
    for x in AXES:
        for z in (-5,5):
            yield 'pad', block(x-.82,x+.82,0,.46,z-.82,z+.82)
            yield 'gold', block(x-.55,x+.55,.46,.74,z-.55,z+.55)
        for foot,head in ((.74,7),(9.62,16)):
            yield from place(wedged_bent(2.5,0,foot/2,head/2),x,0,1,2)
            for s in (-1,1):
                yield from mitesaki(x,head,5*s,s)
                for step in range(3):
                    h = head+.6*step+.48
                    z = s*(5+.6*(step+1)+.28)
                    yield 'gold', block(x-.18,x+.18,h-.12,h+.12,z+min(0,.08*s),z+max(0,.08*s))
    for head in (7,16):
        for z in (-6.8,-5,5,6.8):
            yield from splice(9.6,head+1.8,z,dovetail=head==16)
        for turn in (0,2):
            yield from place(ranma(head),0,0,turn)
    for z in (-5,5):
        for x in (-5,0,5):
            for bottom,top in ((0,5.62),(9.62,14.62)):
                if not bottom and (open_lower or not x):
                    continue
                yield 'lacquer', block(x-2.1,x+2.1,bottom,bottom+1,z-.16,z+.16)
                for u in np.linspace(x-2,x+2,21):
                    yield 'lattice', block(u-.05,u+.05,bottom+1,top,z-.08,z+.08)
                for h in np.linspace(bottom+1,top-.1,7):
                    yield 'gold', block(x-2.1,x+2.1,h,h+.1,z+.08,z+.14)
    for role,m in sanmon.balcony():
        m.vertices[:,0] *= .68
        yield role,m
    for role,m in sanmon.irimoya():
        if role in ('tie','strut'):
            if abs(m.bounds[:,0].mean()) > 10:
                continue
        else:
            m.vertices[:,0] *= .71
        yield role,m
    for turn in (0,2):
        yield from place(crown(),0,0,turn)


def approach():
    for i in range(24):
        z = -20+i*.4
        yield 'approach', block(-5,5,-4.8,-4.6+.2*i,z,z+.4)
        for x in (-5.3,5.3):
            yield 'cheek', block(x-.3,x+.3,-4.8,-4.3+.2*i,z,z+.4)
    yield 'court', block(-28,28,-4.8,0,-10.4,45)


def members():
    yield from approach()
    yield from gate()
    for x in (-26,10):
        yield from place(gallery(0,16),x,0)
    yield from place(kondo.members(),0,27,scale=.82)
