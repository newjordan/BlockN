"""Nan'endō study: eight radial trusses and a cusped south worship canopy."""
from math import pi
import numpy as np
import trimesh
from .kigumi import block, wedged_bent, _V, _W
from .yumedono import drum, sector, frame, SPLAY


def scarf(r, top):
    """Opposed table laps with a transverse locking spline at the shear plane."""
    u = .48/(r*SPLAY)
    for sign in (-1,1):
        def span(a,b):
            return sorted((a*sign,b*sign))
        yield 'stock', sector(r-.18,r+.18,top-.32,top,*span(u,1))
        lo = top-.32 if sign<0 else top-.16
        yield 'table', sector(r-.18,r+.18,lo+.055 if sign>0 else lo,
                               lo+.16 if sign>0 else lo+.105,-u,u)
        for s in (-1,1):
            a,b = sorted((s*u/6,s*u))
            yield 'lip', sector(r-.18,r+.18,top-.215 if sign<0 else top-.16,
                                top-.16 if sign<0 else top-.105,a,b)
    yield 'spline', sector(r-.31,r+.31,top-.215,top-.105,-u/6,u/6)


def truss():
    for role,m in frame():
        if role not in ('purlin','hammer'):
            yield role,m
    for r,h in [(4,13),(7,10.9),(10,9.4)]:
        yield from scarf(r,h)
    for s in (-1,1):
        # Ties taper in plan; the struts below them splay from the inner posts.
        a,b = sorted((s*.46,s*.68))
        yield 'hammer',sector(.85,4.18,13,13.25,a,b)
        m = block(-.09,.09,8.6,13,-3.86,-3.75)
        m.vertices[:,2] += 2.55*_V
        m.vertices[:,0] -= s*.57*SPLAY*m.vertices[:,2]
        yield 'knee',m


def covering():
    courses = [(1,15.9,15.6),(4,13.35,13.25),(7,11,10.9),(10,9.5,9.4),
               (11.8,8.97,8.67),(14,8.82,None)]
    for (a,h,base),(b,k,_) in zip(courses,courses[1:]):
        seat = sector(a,a+.15,base,h)
        seat.vertices[:,1] += _V*(k-h)*.15*(1-_W)/(b-a)
        yield 'seat',seat
        for i in range(56):
            u = i/28-1
            m = sector(a,b,0,.22,u+.009,u+.026)
            m.vertices[:,1] += h+(k-h)*(1-_W)
            yield 'taruki',m
            for j in range(5):
                m = sector(a+(b-a)*j/5,a+(b-a)*(j+1)/5,.22,.36,u,u+1/28)
                m.vertices[:,1] += h+(k-h)*(j+1-_W)/5
                yield 'kawara',m
        m = sector(a,b,.36,.63,-1,-.96)
        m.vertices[:,1] += h+(k-h)*(1-_W)
        yield 'hip',m
    yield 'fascia',sector(14,14.16,8.61,9.18)


def porch():
    yield 'ishi',block(-4,4,0,.6,-20,-12.5)
    for j in range(30):
        yield 'board',block(-4,4,.6,.7,-20+j*.25,-19.75+j*.25)
    for j in range(5):
        yield 'step',block(-3,3,0,.7-.14*j,-20.45-.45*j,-20-.45*j)
    for z in (-13,-16,-19):
        yield from wedged_bent(3,z,.7,5)
        yield 'keta',block(-4,4,5,5.36,z-.19,z+.19)
    def rise(x):
        return 5.7+2.25*np.exp(-.3*x*x)+.32*(x/4)**6
    for i in range(-16,16):
        a,b = i*.25,(i+1)*.25
        x = (a+b)/2
        for z in (-19,-16,-13):
            m = block(x-.07,x+.07,5.36,6,z-.12,z+.12)
            m.vertices[:,1] += _V*(np.interp(m.vertices[:,0],[a,b],[rise(a),rise(b)])-6.18)
            yield 'prop',m
        for role,lo,hi,z,w in [('barge',-.36,.16,-21,.18),('rafter',-.18,0,-20.82,8.32)]+[
                ('kawara',0,.16,-20.82+j*.52,.52) for j in range(16)]:
            m = block(a,b,lo,hi,z,z+w)
            m.vertices[:,1] += rise(m.vertices[:,0])
            yield role,m


def face(i):
    yield from truss()
    yield from covering()
    yield 'ishi',sector(.5,12.5,0,.6)
    for j in range(48):
        yield 'board',sector(.5+j*.25,.75+j*.25,.6,.7)
    for s in (-1,1):
        yield 'plaster',block(*sorted((s*2.8,s*4.04)),.7,5.35,-10,-9.86)
    if i:
        yield 'paper',block(-2.4,2.4,.7,5.35,-10,-9.94)
        for x in np.linspace(-2.34,2.34,25):
            yield 'lath',block(x-.04,x+.04,.7,5.35,-10.1,-10)
        for y in np.linspace(.8,5.2,15):
            yield 'rail',block(-2.4,2.4,y,y+.07,-10.16,-10.1)


def members():
    for i in range(8):
        rot = trimesh.transformations.rotation_matrix(i*pi/4,[0,1,0])
        for role,m in face(i):
            yield role,m.apply_transform(rot)
    yield from porch()
    yield 'core',drum(.5,0,.7)
    yield 'altar',drum(2.5,.7,1.5)
    yield 'gold',drum(2.6,1.5,1.7)
    yield 'crown',drum(1,15.6,16.26)
    for i in range(7):
        y = 16.26+i*.46
        yield 'gold',drum(1.12-.12*i,y,y+.21)
        yield 'spire',drum(.19,y+.21,y+.46)
    yield 'gold',trimesh.creation.icosphere(2,.55).apply_translation([0,20.03,0])
