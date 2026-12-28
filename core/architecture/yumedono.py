"""Octagonal dream hall. Local sectors look south (-Z); radii are apothems in m."""
from math import pi, tan
import numpy as np
import trimesh

from .kigumi import _U, _V, _W, block, mitesaki, solid, wedged_bent

SPLAY = tan(pi/8)


def sector(inner, outer, bottom, top, left=-1, right=1):
    """Cut both ends on the octagon bisectors, including the ring beam mitres."""
    r = outer-(outer-inner)*_W
    return solid(np.column_stack((r*SPLAY*(left+(right-left)*_U),
                                  bottom+(top-bottom)*_V, -r)))


def frame():
    for r, span in [(4, .95), (10, 2.6)]:
        for x in (-span, span):
            yield 'shoe', block(x-.32,x+.32,.7,1,-r-.32,-r+.32)
        yield from wedged_bent(span,-r,1,6)
        for x in (-span, span):
            if r == 10:
                yield from mitesaki(x,6,-r,-1)
            else:
                yield 'capital', block(x-.28,x+.28,6,7.8,-r-.28,-r+.28)
        yield 'ring', sector(r-.23,r+.23,7.8,8.2)
    yield 'eaveplate', sector(11.57,12.03,7.8,8.2)
    for x in (-.95,.95):
        yield 'chord', block(x-.16,x+.16,8.2,8.6,-10.25,-3.75)
        for r,h in [(4,13),(7,11),(10,9.5)]:
            yield 'strut', block(x-.14,x+.14,8.6,h-.32,-r-.14,-r+.14)
        # Paired inclined props from the heels to the middle purlin.
        for sign in (-1,1):
            m = block(x-.12,x+.12,8.6,10.68,-7.12,-6.88)
            m.vertices[:,2] += sign*(2.6-2.18*_V)
            yield 'brace', m
        # Cantilever the lantern seat on narrowing hammer beams.
        m = block(x-.15,x+.15,13,13.25,-4.15,-.8)
        m.vertices[:,0] *= -m.vertices[:,2]/4
        yield 'hammer', m
    for r,h in [(4,13),(7,11),(10,9.5)]:
        yield 'purlin', sector(r-.18,r+.18,h-.32,h if r==4 else h-.1)
    yield 'lantern', sector(.85,1.15,13.25,15.6)
    for x in (-2.6,2.6):
        yield 'outrigger', block(x-.16,x+.16,8.2,8.67,-11.96,-11.64)


def roof():
    # Piecewise fall flattens at the eaves. Purlin crowns follow the soffit.
    for a,b,h,k,n in [(1,4,15.9,13.35,4),(4,7,13.35,11,4),(7,10,11,9.5,4),
                      (10,11.8,9.5,8.97,3),(11.8,14,8.97,8.82,4)]:
        bottom = {1:15.6, 4:13.25, 7:10.9, 10:9.4, 11.8:8.67}[a]
        # A bevel on the downhill half gives each rafter a full-width bearing.
        seat = sector(a,a+.15,bottom,h)
        seat.vertices[:,1] += _V*(k-h)*.15*(1-_W)/(b-a)
        yield 'seat',seat
        for i in range(44):
            u = (i-22)/22
            for j in range(n):
                m = sector(a+(b-a)*j/n,a+(b-a)*(j+1)/n,.22,.36,u,u+1/22)
                m.vertices[:,1] += h+(k-h)*(j+1-_W)/n
                yield 'kawara',m
            m = sector(a,b,0,.22,u+.012,u+.033)
            m.vertices[:,1] += h+(k-h)*(1-_W)
            yield 'taruki',m
        m = sector(a,b,.36,.59,-1,-.965)
        m.vertices[:,1] += h+(k-h)*(1-_W)
        yield 'hip',m
    yield 'fascia',sector(14,14.16,8.61,9.18)


def bay(index):
    for j in range(3):
        yield 'plinth', sector(.5,12.5,.2*j,.2*j+.2)
    for j in range(48):
        yield 'board', sector(.5+j*.25,.75+j*.25,.6,.7)
    yield from frame()
    for s in (-1,1):
        for x in np.linspace(2.9,3.94,6):
            yield 'lath', block(s*x-.04,s*x+.04,.7,5.35,-10.1,-9.9)
        for y in (1,3,5):
            a,b = sorted((s*2.8,s*4.04))
            yield 'rail', block(a,b,y,y+.12,-9.9,-9.8)
    if index%2:
        yield 'paper', block(-2.4,2.4,.7,5.35,-10,-9.95)
        for x in np.linspace(-2.34,2.34,21):
            yield 'lath',block(x-.04,x+.04,.7,5.35,-10.1,-10)
    else:
        for j in range(4):
            yield 'step',block(-2.3,2.3,0,.175*(4-j),-12.9-.4*j,-12.5-.4*j)
    yield from roof()


def drum(radius,low,high):
    m = trimesh.creation.cylinder(radius/np.cos(pi/8), high-low, sections=8)
    m.apply_transform(trimesh.transformations.rotation_matrix(-pi/2,[1,0,0]))
    m.apply_transform(trimesh.transformations.rotation_matrix(pi/8,[0,1,0]))
    return m.apply_translation([0,(low+high)/2,0])


def members():
    for i in range(8):
        rot = trimesh.transformations.rotation_matrix(i*pi/4,[0,1,0])
        for role,m in bay(i):
            yield role,m.apply_transform(rot)
    yield 'core', drum(.5,0,.7)
    yield 'altar', drum(2.4,.7,1.3)
    yield 'gilt', drum(2.15,1.3,1.46)
    yield 'crown', drum(1,15.6,16.26)
    yield 'gilt', drum(1.14,16.26,16.55)
    for j in range(9):
        yield 'spire', drum(.14,16.71+.3*j,19.5 if j==8 else 16.85+.3*j)
        yield 'gilt', drum(.86-.065*j,16.55+.3*j,16.71+.3*j)
    yield 'jewel', trimesh.creation.icosphere(2,.37).apply_translation([0,19.87,0])
