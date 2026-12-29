"""Rasos: imagined Lithuanian midsummer hall over the lagoon. Metres, Y up."""
from math import pi, sin, cos
import numpy as np
from .kigumi import block, solid, _U, _V, _W
from .woolhall import cut_stock


def tangent(x, dx=0):
    return 26-(x*x+2*x*dx)/12


def crossing(reverse=False):
    """Opposed laps in diagonal coordinates. Drive a headed peg from the soffit."""
    a = [-.45,-.14,-.05,.05,.14,.45]
    for k,role in enumerate(('sunward','moonward')):
        def keep(i,j,l):
            long,short = (l,i) if k else (i,l)
            return (1<=short<=3 and (long in (0,4) or j==(k^reverse))
                    and not long==short==2)
        yield role,cut_stock(a,[-.32,0,.32],a,keep)
    b = [-.105,-.05,.05,.105]
    yield 'peg',cut_stock(b,[-.46,-.32,.4],b,lambda i,j,k: j==0 or i==k==1)


def node(x,z):
    for role,m in crossing(bool((x//2)%2)):
        u,h,v = m.vertices.T.copy()
        m.vertices[:] = np.column_stack((x+u-v,tangent(x,u-v)+h,z+u+v))
        yield role,m


def blade(x,z,d):
    # Each end follows its own shoe's tangent plane, not the chord slope.
    m = block(.45,1.55,-.32,.32,-.14,.14) if d==1 else block(-.14,.14,-.32,.32,.45,1.55)
    u,h,v = m.vertices.T.copy()
    p = x+np.where((u+v)>1,2*d,0)
    m.vertices[:] = np.column_stack((x+u-v,tangent(p,x+u-v-p)+h,z+u+v))
    return m


def sun(z):
    for i in range(64):
        a = (i+_U)*pi/32
        for j,(lo,hi) in enumerate(((1,1.6),(4.7,5),(5.4,5.8))):
            r = lo+(hi-lo)*_V
            yield 'amber',solid(np.column_stack((r*np.sin(a),17+r*np.cos(a),z+.42*_W)))
        for lo,hi in [(1.6,4.7),(5,5.4),(5.8,6.1+1.2*(i%2))]:
            t = (i+.33+.34*_U)*pi/32
            r = lo+(hi-lo)*_V
            yield 'ray',solid(np.column_stack((r*np.sin(t),17+r*np.cos(t),z+.32*_W)))


def members():
    yield 'lagoon',block(-38,38,-2,-1.8,-45,40)
    for j in range(256):
        z = -32+j*.25
        yield 'deck',block(-17,17,.65,1,z,z+.245)
    for x in range(-16,17,4):
        yield 'beam',block(x-.32,x+.32,0,.65,-32,32)
        for z in range(-30,31,3):
            yield 'pile',block(x-.3,x+.3,-2,0,z-.3,z+.3)
    for x in range(-14,15,2):
        for z in range(-28+(x%4),29,4):
            yield from node(x,z)
            w = .5*(_U-.5)
            for d in (-.19,.19):
                yield 'packer',solid(np.column_stack((x+w,tangent(x,w)+.32+.10*_V,z+d+.16*(_W-.5))))
            for d in (-1,1):
                if z<28 and abs(x+2*d)<=14:
                    yield 'rib',blade(x,z,d)
    for side in (-1,1):
        x = 14*side
        yield 'plate',block(x-.65,x+.65,7.8,8,-29,29)
        for z in range(-26,27,4):
            yield 'mast',block(x-.48,x+.48,1,7.8,z-.48,z+.48)
            # Sloped bearing against the two downhill lap tails.
            w = .23*side+.22*(_U-(side<0))
            yield 'seat',solid(np.column_stack((x+w,8+_V*(tangent(x,w)-8.32),z-.6+1.2*_W)))
            for d in (-1,1):
                m = block(x-.16,x+.16,4,7.8,-.16,.16)
                m.vertices[:,2] += z+d*(.48+.36*(m.vertices[:,1]-4))
                yield 'brace',m
        for j in range(224):
            z = -28+.25*j
            if (z+26.5)%4<1:
                continue
            h = 4.8+2*cos(pi*z/4)
            yield 'reed',block(x-.12,x+.12,1,h,z,z+.21)
            yield 'paint',block(x-.12,x+.12,h,h+.35,z,z+.21)
        z = 29*side
        yield from sun(z)
        for x in (-5,5):
            yield 'mast',block(x-.35,x+.35,1,23,z+.42,z+.9)
        yield 'beam',block(-9,9,9,9.6,z+.42,z+.9)
    for i in range(120):
        x = -15+(i+_U)/4
        for j in range(120):
            yield ('copper','jade','sea')[(i+j//3+i*j)%3],solid(np.column_stack(
                (x,tangent(x)+.57+.12*_V,-30+(j+_W)/2)))
    for z in range(-28,29,2):
        for i in range(-30,30):
            x = (i+_U)/2
            yield 'lath',solid(np.column_stack((x,tangent(x)+.42+.15*_V,z-.28+.56*_W)))
    for i in range(6):
        yield 'dais',block(-9+i*.6,9-i*.6,1+.24*i,1.24+.24*i,14+.6*i,26)
