"""Dong-inspired communal drum tower. Four pierced fir masts, Y up in metres."""
from math import pi, sin, cos
import numpy as np
from core.architectural_geometry import extrude_profile
from .garan import place
from .huanghe import turn
from .kigumi import block, solid, _U, _V, _W
from .yumedono import sector, SPLAY


def frame(foot, y):
    """Two full-span combs lap inside each cruciform mast opening."""
    for x in (-1.9,1.9):
        for z in (-1.9,1.9):
            yield 'mast', block(x-.38,x+.38,foot,y,z-.38,z+.38)
            for i in (-1,1):
                for j in (-1,1):
                    a,b = x+.27*i,z+.27*j
                    yield 'horn', block(a-.11,a+.11,y,y+.56,b-.11,b+.11)
    for axis in range(2):
        outline = [(-4.85,0),(4.85,0),(4.85,.56)]
        for x in (1.9,-1.9):
            outline.extend([(x+.16,.56),(x+.16,.28),(x-.16,.28),(x-.16,.56)])
        outline.append((-4.85,.56))
        for z in (-1.9,1.9):
            profile = [(x,y+(.56-h if axis else h)) for x,h in outline]
            yield from place([('warp' if not axis else 'weft',extrude_profile(profile,.32))],
                             z*axis,z*(1-axis),axis)


def face(level,y):
    outer = [11.8,9.6,8.6][level] if level<3 else 8.2-.31*(level-3)
    inner = .32 if level==12 else 3.32
    yield 'ring', sector(4.42,4.72,y+.56,y+.94)
    # Flat bearing across ring, then flare at each hip beyond the bearing.
    def strip(u,r,offset):
        h = y+1.12+.36*np.maximum(4.42-r,0)**1.55
        h += .95*u**8*(np.maximum(r-4.72,0)/(outer-4.72))**2
        return solid(np.column_stack((r*SPLAY*u,h+offset,-r)))
    n = round(outer*3)
    stops = np.r_[np.linspace(outer,4.72,6),np.linspace(4.42,inner,5)]
    for i in range(n):
        u = 2*(i+_U)/n-1
        for a,b in zip(stops,stops[1:]):
            r = a+(b-a)*_W
            yield 'kawara',strip(u,r,.12*_V)
            if i%2==0:
                yield 'rib',strip(u+(.5-_U)*1.36/n,r,.18*(_V-1))
        yield 'fringe',strip(u,outer-.1*_W,-.32+.32*_V)
    if level<12:
        for i in range(12):
            yield 'lattice',sector(3.12,3.32,y+1.74,y+3,i/6-1,(i+.43)/6-1)
        for h in (1.54,2.8):
            yield 'band',sector(3.06,3.32,y+h,y+h+.2)


def drum():
    for x in (-1.28,1.28):
        yield 'hanger',block(x-.09,x+.09,5.45,7,-.09,.09)
    yield 'yoke',block(-1.52,1.52,7,7.24,-.18,.18)
    for x in (-1.7,1.7):
        yield 'carrier',block(x-.18,x+.18,7,7.24,-1.52,1.52)
    for i in range(48):
        a,b = 2*pi*i/48,2*pi*(i+1)/48
        angle = a+(b-a)*_U
        for j in range(8):
            z = (j+_W-4)*.37
            r = 1.24-.14*z*z-.12*_V
            yield 'stave',solid(np.column_stack((r*cos(a)-r*(cos(a)-cos(b))*_U,
                                                5+r*np.sin(angle),z)))
        for sign in (-1,1):
            r = .934-.93*_V
            yield 'hide',solid(np.column_stack((r*np.cos(angle),5+r*np.sin(angle),sign*1.52+.08*(_W-.5))))
    for x in (-1.28,1.28):
        yield 'lug',block(x-.09,x+.09,4.88,5.45,-.15,.15)


def members():
    for k in range(8):
        def court():
            for j in range(5):
                yield 'ishi',sector(.01,13-j*.42,.2*j,.2*j+.2)
            for j in range(40):
                yield 'board',sector(.01,11.3,1,1.18,j/20-1,(j+1)/20-1)
            for x in (-2.6,2.6):
                yield 'pad',block(x-.48,x+.48,1.18,1.7,-8.48,-7.52)
                yield 'post',block(x-.31,x+.31,1.7,9.76,-8.31,-7.69)
                for d in (-1,1):
                    m = block(x-.13,x+.13,7.1,9.76,-8.13,-7.87)
                    m.vertices[:,0] += d*(.31+1.1*_V)
                    yield 'brace',m
            yield 'bench',block(-2.12,2.12,1.58,1.72,-8.3,-7.7)
            yield 'plate',sector(7.7,8.3,9.76,9.94)
        yield from turn(court(),k*pi/4)
    yield from drum()
    foot = 1.18
    for level in range(13):
        y = 9+3*level
        yield from frame(foot,y)
        foot = y+.56
        for k in range(8):
            yield from turn(face(level,y),k*pi/4)
    for x in (-1.9,1.9):
        yield 'capbeam',block(x-.25,x+.25,45.56,45.9,-2,2)
    yield 'bridge',block(-2,2,45.9,46.16,-.3,.3)
    yield 'crown',block(-.3,.3,46.16,53,-.3,.3)
    for j in range(8):
        d = 1.14-.13*j
        yield 'bead',block(-d,d,49.4+.41*j,49.62+.41*j,-d,d)
