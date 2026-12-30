"""Zinkenbrücke. Imaginary Swiss lake gallery on splayed spruce fans. Y up, m."""
import numpy as np
from .garan import place
from .kigumi import block
from .lucerne import gable, railing, tower
from .woolhall import cut_stock


KNOTS = np.arange(-26,27,4)
LEVELS = -.75 - (KNOTS**2-4)/48
SEAMS = range(-24,25,4)
CHEEKS = np.linspace(-1,1,6)


def form(mesh, lane):
    # Affine on each facet: cut shared bearing faces before raising the arch.
    x,y,z = mesh.vertices.T
    h = np.interp(x,KNOTS,LEVELS)
    z += lane*(2+.038*(h+.75))
    y += h
    return mesh


def rib(lane=0, draft=.035):
    """Five interleaved cheeks. Two vertical oak keys driven from opposite faces."""
    if not 0 < draft < .08:
        raise ValueError('key draft')
    for i,a in enumerate(range(-28,28,4)):
        b = a+4
        cuts = (-.8,-.49,-.19,.19,.49,.8)
        xs = ([a] if a==-28 else [a+t for t in cuts])+[a+2]
        xs += [b] if b==28 else [b+t for t in cuts]

        def keep(j,k,l):
            mid = (xs[j]+xs[j+1])/2
            offset = .8 if k%2 else -.8
            if not (a+(offset if i else 0)<mid<b+(offset if b<28 else 0)):
                return False
            return l!=1 or not any(.19<abs(mid-s)<.49 for s in (a,b) if s in SEAMS)

        m = cut_stock(xs,CHEEKS,[-.45,-.21,.21,.45],keep)
        x,y,z = m.vertices.T
        for s in (a,b):
            if s not in SEAMS:
                continue
            for sign in (-1,1):
                d = x-s-sign*.34
                mask = abs(d)<.16
                x[mask] += np.sign(d[mask])*sign*draft*y[mask]
        yield 'spruce' if i%2 else 'heart',form(m,lane)
        if b<28:
            for sign in (-1,1):
                key = cut_stock([-.15,.15],[-1.32,*CHEEKS,1.32],[-.21,.21],lambda *_: True)
                x,y,z = key.vertices.T
                x += b+sign*.34+np.sign(x)*sign*draft*y
                yield 'frontkey' if sign<0 else 'backkey',form(key,lane)


def span():
    for lane in range(-2,3):
        yield from rib(lane)
        for x in KNOTS:
            post = cut_stock([x-.29,x,x+.29],[1,2],[-.32,.32],lambda *_: True)
            top = post.vertices[:,1]==2
            form(post,lane)
            post.vertices[top,1] = .68
            post.vertices[top,2] += 2*lane-post.vertices[top,2].mean()
            yield 'spandrel',post
        yield 'stringer',block(-28,28,.68,1.1,2*lane-.41,2*lane+.41)
    for i in range(112):
        x = i*.5-28
        yield 'joist',block(x+.08,x+.42,1.1,1.44,-5,5)
    for i in range(40):
        yield 'deck',block(-28,28,1.44,1.6,i/4-5,(i+1)/4-5)


def members():
    for x in (-56,0,56):
        yield from place(span(),x,0)
    for x in (-84,-28,28,84):
        yield 'capbeam',block(x-2,x+2,-17,-15.75,-5,5)
        for dx in (-1,1):
            for z in range(-4,5):
                yield 'pile',block(x+dx-.38,x+dx+.38,-23,-17,z-.37,z+.37)
    for x in (-28,28):
        for role,m in place(tower(),x,13):
            if role=='pile':
                m.vertices[m.vertices[:,1]<-9,1] = -23
            yield role,m
        yield 'landing',block(x-4,x+4,1.15,1.6,5,6)
    for i,x in enumerate(range(-84,85,4)):
        yield from place(gable(i),x,0)
        if x==84:
            break
        for s in (-1,1):
            if s<0 or abs(x+2) not in (26,30):
                yield from railing(x,4*s)
            for j in range(18):
                for k in range(12):
                    a = x+k/3
                    m = block(a,a+.332,11.1,11.23,*sorted([s*j*.3,s*(j+1)*.3]))
                    m.vertices[:,1] -= abs(m.vertices[:,2])
                    yield 'kawara',m
