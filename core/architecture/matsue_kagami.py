"""Matsue Kagami — conjectural lake theatre, cycloidal lantern gearing. Y up, m."""
from functools import lru_cache
import numpy as np
import trimesh
from core.architectural_geometry import extrude_profile
from .kigumi import block, sori, tokyo
from .mino import sleeve
from .woolhall import cut_stock

SITES = range(-36,37,18)
H = 7
D = 6.25
P = np.pi/4  # unit pitch radius
PINS = np.round(np.array([(np.cos(i*P),np.sin(i*P)) for i in range(8)]),10)


def wheel():
    # Square arbor and eight through dogs. Round the rim outside the mortises.
    grid = [-1.2,-1.05,-.95,-.7571067812,-.6571067812,-.14,-.05,.05,.14,
            .6571067812,.7571067812,.95,1.05,1.2]
    holes = {(1,6),(11,6),(6,1),(6,11),(3,3),(9,3),(3,9),(9,9)}
    for s in (-1,1):
        cheek = cut_stock(grid,grid,[-.09,.09],lambda i,j,k:(i,j) not in holes
                          and not(5<=i<=7 and 5<=j<=7))
        v = cheek.vertices[:,:2]
        radius = np.linalg.norm(v,axis=1)
        outer = radius>1.08
        r = radius[outer]
        edge = 1.2*r/np.abs(v[outer]).max(1)
        v[outer] *= ((1.08+.12*(r-1.08)/(edge-1.08))/r)[:,None]
        yield 'wheel',cheek.apply_translation([0,0,s*.33])
    yield 'arbor',block(-.14,.14,-.14,.14,-1.18,1.18)
    for x,y in PINS:
        yield 'roller',trimesh.creation.cylinder(.09,.48,sections=32).apply_translation([x,y,0])
        for z in (-.37,.37):
            yield 'dog',block(x-.05,x+.05,y-.05,y+.05,z-.13,z+.13)
    for z in (-.85,.85):
        yield 'journal',sleeve(.44,.14,.24,True).apply_transform(
            [[0,1,0,0],[0,0,1,0],[1,0,0,z],[0,0,0,1]])


@lru_cache(None)
def tooth():
    # Envelope of a roller in translating rack coordinates (cos a, a - sin a).
    a = np.linspace(-1.5,1.5,4001)
    profile = [(-1.46,-P/2)]
    for y in np.linspace(-P/2,P/2,65):
        d = .096**2-(y-a+np.sin(a))**2
        limit = (-np.cos(a[d>=0])-np.sqrt(d[d>=0])).min()
        profile.append((min(-.69,limit),y))
    return extrude_profile(profile+[(-1.46,P/2)],.36)


def screen():
    for s in (-1,1):
        for i in range(-8,6):
            m = tooth().copy()
            if s<0:
                m.apply_scale([-1,1,1])
            yield 'rack',m.apply_translation([s*D,H+i*P,0])
        x = s*4.7
        yield 'stile',block(x-.09,x+.09,H-8.5*P,H+5.5*P,-.18,.18)
    for j in range(46):
        y = -4.6+j*.2
        m = block(-1,1,y,y+.2,-.06,.06)
        v = m.vertices
        v[:,0] *= np.sqrt(4.6**2-v[:,1]**2+.0001)
        yield 'moon',m.apply_translation([0,6,0])
    for j in range(-5,6):
        yield 'rib',block(-4.61,4.61,5.96+j*.88,6.04+j*.88,.06,.16)
    for j in range(96):
        m = block(4.48,4.61,0,1,-.12,-.06)
        x,y,z = m.vertices.T
        a = (j+y)*np.pi/48
        x[:],y[:] = x*np.cos(a),6+x*np.sin(a)
        yield 'rim',m


def motion():
    for x in SITES:
        for s in (-1,1):
            for r,m in wheel():
                yield r,m.apply_translation([x+s*D,H,0])
        for r,m in screen():
            yield r,m.apply_translation([x,0,0])


def roof(a,b,h,rise):
    yield from sori(a,b,b-.12,rise,h,9)
    yield 'ridge',block(b-a-.4,a-b+.4,h+rise,h+rise+.46,-.2,.2)


def tower():
    for z in (-.85,.85):
        yield 'bearing',sleeve(.4,.245,.38,False,True).apply_transform(
            [[0,1,0,0],[0,0,1,0],[1,0,0,z],[0,0,0,1]])
        for lo,hi in [(0,H-.38),(H+.38,17)]:
            yield 'standard',block(-.32,.32,lo,hi,z-.2,z+.2)
        yield from tokyo(0,17,z,np.sign(z))
        for y in (3,11,15):
            yield 'nuki',block(-.45,.45,y,y+.27,z-.32,z+.32)
    yield 'cap',block(-.46,.46,17.64,17.9,-1.36,1.36)
    yield from roof(2.45,2.3,17.86,2.6)
    yield 'spire',block(-.11,.11,20.9,22.4,-.11,.11)


def gallery(a,h,z):
    for x in range(-a,a+1,3):
        for s in (-1,1):
            d = z+s*4
            yield 'post',block(x-.19,x+.19,h,h+6,d-.19,d+.19)
            yield from tokyo(x,h+6,d,s)
        yield 'tie',block(x-.16,x+.16,h+5.5,h+5.8,z-4.4,z+4.4)
        if x==a:
            continue
        for j in range(8):
            t = x+j*.375
            yield 'paper',block(t,t+.32,h+.4,h+5.4,z+3.86,z+3.94)
            yield 'renji',block(t+.32,t+.375,h+.4,h+5.4,z+3.86,z+3.94)
        for j in range(5):
            for k in range(3):
                t,d = x+.06+k,z-3.7+j*1.48
                yield 'mat',block(t,t+.9,h,h+.055,d,d+1.42)
                yield 'seat',block(t+.13,t+.77,h+.055,h+.19,d+.48,d+1.1)
        for j in range(3):
            for k in range(8):
                t,d = x+j,z-4+k
                yield 'coffer',block(t,t+.94,h+5.84,h+6,d,d+.94)
                yield 'boss',block(t+.32,t+.62,h+5.78,h+5.84,d+.32,d+.62)
    for s in (-1,1):
        d = z+4*s
        yield 'keta',block(-a-.5,a+.5,h+6.64,h+6.94,d-.25,d+.25)
    for r,m in roof(a+2,6,h+6.94,4):
        yield r,m.apply_translation([0,0,z])


def members():
    yield 'lake',block(-62,62,-4,-3,-24,50)
    for x in range(-45,46,3):
        for z in range(-6,37,3):
            yield 'pile',block(x-.23,x+.23,-4,-.38,z-.23,z+.23)
        yield 'joist',block(x-.22,x+.22,-.38,-.18,-7,37)
    for i in range(176):
        z = -7+i*.25
        yield 'board',block(-46,46,-.18,0,z,z+.25)
    for x in SITES:
        for s in (-1,1):
            for r,m in tower():
                yield r,m.apply_translation([x+s*D,0,0])
            t = x+s*4.7
            for z in (-.29,.29):
                yield 'guide',block(t-.14,t+.14,0,16,z-.1,z+.1)
    for i in range(3):
        a,h,z = 45-6*i,5*i,8+12*i
        if i:
            for x in range(-a,a+1,3):
                for d in (z-4,z,z+4):
                    yield 'post',block(x-.24,x+.24,0,h-.4,d-.24,d+.24)
            yield 'deck',block(-a-.5,a+.5,h-.4,h,z-4.5,z+4.5)
        yield from gallery(a,h,z)
    yield from motion()
