"""Gifu Kagari — imagined Nagara fishing muster, metres Y up.
Prescribed boom, damped point pendulum at the fire pan; no boat dynamics.
"""
from functools import lru_cache
from math import sin, cos, pi
import numpy as np
from trimesh.transformations import rotation_matrix
from . import renritsu, ukai
from .nagoya_enso import beam, rod
from .takayama_shishi import oval
from .woolhall import block, cut_stock

SITES = [(25+21*i+2*(j%2),3.3,-20-7*j-abs(i)) for j in range(4) for i in range(-2,3)]
SPAN = 4.8


def fork(p=.05):
    """Through-key binds twin cheeks to a stepped stem below the swing lane."""
    x = [-.16,-p,p,.16]
    y = [-2.7,-1.34,-1-p,-1+p,-.58,-.16]
    z = [-.26,-.10,.10,.26]
    yield 'stem',cut_stock(x,y,z,lambda i,j,k: j==0 or k==1 and j<4 and (i,j)!=(1,2))
    for s in (-1,1):
        yield 'horn',cut_stock(x,y,sorted([s*.10,s*.26]),lambda i,j,k: j>0 and (i,j)!=(1,2))
        yield 'eye',beam(0,s*.18)
    yield 'key',block(-p,p,-1-p,-1+p,-.38,.38)
    yield 'pin',rod(0,-.27,.27,.065)
    for z0 in (-.32,.27):
        yield 'boss',rod(0,z0,z0+.05,.11)


def boom():
    m = beam(1,0)
    v = m.vertices
    v[v[:,0]>.601,0] += SPAN-1.2
    v[np.isclose(v[:,0],.6),0] = SPAN/2
    yield 'spar',m
    yield 'pin',rod(SPAN,-.26,.26,.065)
    for i in range(10):
        x = .4+i*.43
        yield 'band',block(x,x+.057,-.165,.165,-.085,.085)


def fire():
    for s in (-1,1):
        yield 'hanger',beam(0,s*.18)
        yield 'strap',block(-.045,.045,-.6,-.16,s*.18-.035,s*.18+.035)
    yield 'yoke',block(-.07,.07,-.68,-.6,-.24,.24)
    for role,m in ukai.swivel(0):
        if role in ('sling','cage','ember','hoop','pan'):
            yield role,m.apply_translation([0,.14,3])
    for i in range(13):
        a = 2*pi*i/13
        yield oval('flame' if i%2 else 'coal',[.31*cos(a),-1.16,.31*sin(a)],[.124,.48+.19*sin(4*a),.124])


@lru_cache(None)
def cycle():
    # Integrate tangential acceleration until transients decay, 8 steps/frame.
    h = 1/480
    w = 2*pi/5
    b = speed = 0.
    samples = []
    for k in range(2400*12):
        phase = k*h*w
        a = .12+.21*sin(phase)
        if k%8==0 and k>=2400*11:
            samples.append((a,b))
        da,dda = .21*w*cos(phase),-.21*w*w*sin(phase)
        ax = -SPAN*(cos(a)*da**2+sin(a)*dda)
        ay = SPAN*(cos(a)*dda-sin(a)*da**2)
        speed -= h*((ax*cos(b)+(9.81+ay)*sin(b))/1.9+.85*speed)
        b += h*speed
    return np.array(samples)


def groups(t):
    for i,site in enumerate(SITES):
        a,b = cycle()[(np.rint(t*60).astype(int)+37*i)%300].T
        base = np.broadcast_to(site,(len(t),3))
        yield base,a,boom
        yield base+SPAN*np.column_stack([np.cos(a),np.sin(a),0*t]),b,fire


def moving():
    for pos,a,parts in groups(np.zeros(1)):
        for role,m in parts():
            yield role,m.apply_transform(rotation_matrix(a[0],[0,0,1])).apply_translation(pos[0])


def boat():
    for role,m in ukai.boat(0):
        if role in ('sole','strake','seat','transom'):
            yield role,m.apply_transform(rotation_matrix(-pi/2,[0,1,0])).apply_translation([1.65,-3.3,0])
    yield from fork()
    yield "cleat",block(-3.09,-2.91,-2.62,-2.29,-1.78,-1.56)
    for i in range(6):
        x,z = -6+1.6*i,-2.37-.32*sin(i*2)
        yield oval('ink',[x,-3.24,z],[.45,.17,.18])
        yield 'ink',ukai.rod((x+.19,-3.22,z),(x+.34,-2.82,z),.074)
        yield oval('ink',[x+.36,-2.81,z],[.15,.102,.095])
        yield 'bill',ukai.rod((x+.45,-2.81,z),(x+.66,-2.84,z),.035)
        yield 'cord',ukai.rod((-3,-2.33,-1.65),(x+.23,-3.11,z),.009)


def members():
    yield from renritsu.members()
    yield 'water',block(-38,79,-2,0,-51,-12)
    for site in SITES:
        for role,m in boat():
            yield role,m.apply_translation(site)
    yield from moving()
