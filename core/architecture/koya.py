"""Kōya-inspired octagonal mandala hall. Speculative opposed shims, Y up, m."""
from math import cos, sin, pi
import numpy as np
from .kigumi import block
from .woolhall import cut_stock
from .hida import timber

A = pi/8
LIGHTS = (5,9,11,14,17,20,23,26)


def yoke(drop):
    # Local zero at the top bearing. The paired shims together fill the eye.
    yield 'girder',cut_stock([-.75,-.14,.14,.75],[-.64,0],[-.36,-.16,.16,.36],
                             lambda i,j,k: i!=1 or k!=1)
    yield 'hanger',cut_stock([-.14,-.09,.09,.14],[-drop,0,.24,.43],[-.16,.16],
                             lambda i,j,k: i!=1 or j!=1)
    for role,y in [('sole',0),('draw',.12)]:
        m = block(-.09,.09,y,y+.12,-.6,.6)
        v = m.vertices
        mid = np.isclose(v[:,1],.12)
        v[mid,1] += .12*v[mid,2]
        yield role,m


def sector(role,r,s,u,v,height,h):
    # Fractions along each chord; radial ends bisect the arris exactly.
    m = block(r,s,0,h,u,v)
    x,y,z = m.vertices.T
    y += height(x,z)
    z *= x*sin(A)
    x *= cos(A)
    return role,m


def light(x,y,z,gold):
    yield 'cord',block(x-.014,x+.014,y-.42,y,z-.014,z+.014)
    yield 'hood',block(x-.16,x+.16,y-.5,y-.42,z-.16,z+.16)
    yield 'amber' if gold else 'silk',block(x-.11,x+.11,y-.92,y-.5,z-.11,z+.11)
    yield 'foot',block(x-.14,x+.14,y-.98,y-.92,z-.14,z+.14)
    for i in (-.115,.115):
        for k in (-.115,.115):
            yield 'rib',block(x+i-.012,x+i+.012,y-.92,y-.5,z+k-.012,z+k+.012)


def mandala():
    for j,n in enumerate(LIGHTS):
        r = 4+1.5*j
        y = 8+.65*j
        for role,m in yoke(15-y):
            yield role,m.apply_translation([r,15,0])
        yield sector('chord',r-.21,r+.21,-1,1,lambda x,z:y-.23,.23)
        for i in range(n):
            yield from light(r*cos(A),y-.23,r*sin(A)*(2*i+1-n)/n,(i+j)%3)


def roof(inner,outer,base,rise):
    def pitch(x,z):
        t = (outer-x)/(outer-inner)
        return base+rise*(.28*t+.72*t*t)+1.12*z**6*(1-t)**3
    for i in range(16):
        a = inner+(outer-inner)*i/16
        b = inner+(outer-inner)*(i+1)/16
        for k in range(40):
            yield sector('kawara',a,b,k/20-1,(k+1)/20-1,pitch,.18)
        for k in range(-10,10):
            u = k/10
            def point(r):
                return r*cos(A),pitch(r,u)-.08,r*sin(A)*u
            yield 'hip' if k==-10 else 'rafter',timber(point(a),point(b),.085)
        yield sector('hipcap',a,b,-1,-.963,lambda x,z:pitch(x,z)+.18,.26)


def bay():
    yield sector('plinth',.6,20,-1,1,lambda x,z:0,1.45)
    for i in range(64):
        yield sector('board',.6,20,i/32-1,(i+1)/32-1,lambda x,z:1.45,.15)
    for r,h in [(2.8,14.36),(15.7,14.36),(19,10)]:
        yield 'ishi',block(r-.59,r+.59,1.6,2,-.59,.59)
        yield 'post',block(r-.38,r+.38,2,h-1.2,-.38,.38)
        for i in range(5):
            w = .53+i*.29
            d = .34
            if i%2:
                w,d = d,w
            y = h-1.2+.24*i
            yield 'bracket',block(r-w,r+w,y,y+.24,-d,d)
        yield sector('nuki',r-.24,r+.24,-1,1,lambda x,z:h-.24,.24)
    for r,base,top in [(15.7,14.36,16.5),(9,19,19.8),(2.8,15,26.5)]:
        yield 'king',block(r-.2,r+.2,base,top,-.2,.2)
        yield sector('plate',r-.2,r+.2,-1,1,lambda x,z:top-.24,.24)
    # Clerestory stools carry the upper eaves across the open light band.
    yield 'stool',block(8.82,9.18,19.8,22.65,-.18,.18)
    yield sector('plate',8.8,9.2,-1,1,lambda x,z:22.65,.22)
    for a,b,h,rise in [(15,22,9.7,3.7),(8,18,15.5,5.3),(.55,11,22,7)]:
        yield from roof(a,b,h,rise)
    yield 'strut',timber((2.8,15,0),(9,19,0),.21)
    yield 'strut',timber((15.7,16,0),(9,19,0),.21)
    for k in range(48):
        if 17<=k<31:
            continue
        u = k/24-1
        yield sector('screen',18.93,19,u,u+1/24,lambda x,z:1.6,7.2)
        yield sector('renji',19,19.1,u,u+.008,lambda x,z:1.6,7.2)
    for i in range(8):
        yield 'tread',block(20*cos(A)+i*.38,20*cos(A)+(i+1)*.38,0,1.6-.2*i,-2,2)


def members():
    yield 'altar',block(-1,1,0,3.5,-1,1)
    yield 'spire',block(-.52,.52,28.4,34,-.52,.52)
    for i in range(9):
        w = 1.35-.09*i
        yield 'finial',block(-w,w,29.3+.46*i,29.5+.46*i,-w,w)
    for i in range(8):
        for angle,build in [(2*i*A,bay),(2*i*A,mandala)]:
            for role,m in build():
                # Chords and roof sectors straddle the normal between posts.
                t = angle if role in ('girder','hanger','sole','draw','ishi','post','bracket','king','strut') else angle+A
                c,s = cos(t),sin(t)
                yield role,m.apply_transform([[c,0,-s,0],[0,1,0,0],[s,0,c,0],[0,0,0,1]])
