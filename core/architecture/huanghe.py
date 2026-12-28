"""Yellow Crane Tower study. Octagonal radii measured normal to each face."""
from math import cos, sin, pi
import numpy as np
from core.architectural_geometry import extrude_profile
from .kigumi import block, _U, _W
from .yumedono import sector, SPLAY

C = cos(pi/8)


def turn(parts, angle, y=0):
    c,s = cos(angle),sin(angle)
    for role,m in parts:
        m.vertices = m.vertices @ np.array([[c,0,s],[0,1,0],[-s,0,c]]) + [0,y,0]
        yield role,m


def corner(r):
    """Raking hip trapped in a closed shoe. A transverse spline bites all three rebates."""
    def stock():
        for role,a,b,d,z in [('dragon',-2/C,5/C,.36,0),
                             ('jaw',-.6,.6,.18,-.27),('jaw',-.6,.6,.18,.27)]:
            outline = [(a,-.56),(b,-.56),(b,0),(.13,0),(.13,-.24),
                       (-.13,-.24),(-.13,0),(a,0)]
            yield role,extrude_profile(outline,d).apply_translation((0,0,z))
        yield 'spline',block(-.13,.13,-.24,0,-.59,.59)
        yield 'lid',block(-.6,.6,0,.16,-.36,.36)
        yield 'sole',block(-.6,.6,-.78,-.56,-.36,.36)
    for role,m in stock():
        m.vertices[:,1] += 9.25+.4*C*m.vertices[:,0]
        yield role,m.apply_translation(((r-1)/C,0,0))
    post = block((r-1)/C-.31,(r-1)/C+.31,0,8.47,-.31,.31)
    high = post.vertices[:,1]>0
    post.vertices[high,1] += .4*C*(post.vertices[high,0]-(r-1)/C)
    yield 'pillar',post


def canopy(r, crown):
    for j in range(10):
        a = r-1+j*.5
        t = (j+1-_W)/10
        for i in range(32):
            for role,l,h,b,d in [('amber' if i%2 else 'ochre',0,1,0,.16),
                                 ('rib',.31,.69,-.19,0)]:
                u = (i+l+(h-l)*_U-16)/16
                m = sector(a,a+.5,b,d,(i+l-16)/16,(i+h-16)/16)
                m.vertices[:,1] += 9.25-2.25*(2*t-t*t)+u**6*(6.5*t-2.25*t*t)
                yield role,m
    if crown:
        for j in range(12):
            step = (r-1.6)/12
            for i in range(32):
                m = sector(.6+j*step,.6+(j+1)*step,9.25,9.41,i/16-1,(i+1)/16-1)
                m.vertices[:,1] += 9*((j+1-_W)/12-1)**2
                yield 'amber' if i%2 else 'ochre',m
        yield 'spire',sector(.35,.6,-40.88,19)
        for i in range(7):
            yield 'gold',sector(.02,1.1-i*.14,19+i*.44,19.44+i*.44)


def gallery(r, crown):
    # Open central well; concentric beams carry radial floor joists.
    for k in range(24):
        yield 'board',sector(3,r,-.2,0,k/12-1,(k+1)/12-1)
    for d in (3.4,r-3):
        yield 'ring',sector(d-.28,d+.28,-.88,-.5)
        for x in (-.56*d*SPLAY,.56*d*SPLAY):
            yield 'pillar',block(x-.22,x+.22,0,9.12,-d-.22,-d+.22)
    for k in range(8):
        yield 'joist',sector(3,r,-.5,-.2,k/4-.91,k/4-.84)
    for y in (.25,.96,1.27):
        yield 'rail',sector(r-.24,r-.08,y,y+.11)
    for k in range(24):
        yield 'baluster',sector(r-.22,r-.1,0,1.27,k/12-.99,k/12-.96)
    for k in range(48):
        if not 20<=k<28:
            yield 'screen',sector(r-3.08,r-2.92,0,5.2,k/24-1,k/24-.98)
    for y in (1,3,5):
        yield 'lintel',sector(r-3.14,r-2.86,y,y+.2,-1,-1/6 if y<5 else 1)
        if y<5:
            yield 'lintel',sector(r-3.14,r-2.86,y,y+.2,1/6,1)
    yield 'frieze',sector(r-3.18,r-2.82,5.2,9.12)
    for x in (-.48*r*SPLAY,0,.48*r*SPLAY):
        yield 'pillar',block(x-.21,x+.21,0,5,-r+.79,-r+1.21)
        for j in range(4):
            y,z = 5+j*.46,-r+1-.65*j
            yield 'dou',block(x-.23,x+.23,y,y+.14,z-.23,z+.23)
            yield 'ang',block(x-.14,x+.14,y+.14,y+.3,z-.89,z+.33)
            yield 'gong',block(x-.97,x+.97,y+.3,y+.46,z-.8,z-.5)
            for s in (-.74,.74):
                yield 'ear',block(x+s-.12,x+s+.12,y+.46,y+.6,z-.8,z-.5)
    yield 'purlin',sector(r+1.46,r+1.74,6.84,7.3284)
    yield from canopy(r,crown)
    yield from turn(corner(r),-3*pi/8)


def members():
    for face in range(8):
        angle = face*pi/4
        for j in range(4):
            for k in range(16):
                yield from turn([('ishi',sector(.02,20-j,j*.75,j*.75+.75,k/8-1,(k+1)/8-1))],angle)
        for level in range(5):
            yield from turn(gallery(15-level,level==4),angle,3.88+10*level)
