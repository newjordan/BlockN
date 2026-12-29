"""Matsumoto Mai — imagined tsukimi festival. Nine-stick folding fans with
articulated outer garlands. Prescribed angles, solved elbows; Y up in metres.
"""
from functools import partial
import numpy as np
import trimesh
from . import renritsu, ukai
from .nagoya_enso import beam, rod
from .takayama_shishi import oval
from .kigumi import block

SITES = [(20+14*i+7*k,3.65,-20-10*k-abs(i)) for k in range(2) for i in range(-4,5-k)]
R, L = 4., .72


def pivot(r=.065):
    yield 'spindle',rod(0,-.81,.81,r)
    for s in (-1,1):
        yield 'gilt',rod(0,.84*s-.03,.84*s+.03,.126)
        yield 'palm',beam(0,.72*s,r)
        yield 'grip',block(-.11,.11,-.51,-.16,s*.72-.08,s*.72+.08)
    yield 'hilt',block(-.13,.13,-.69,-.51,-.8,.8)
    for i in range(-4,4):
        yield 'washer',trimesh.creation.annulus(r+.003,.13,height=.086,sections=48).apply_translation([0,0,.15*(i+.5)])


def leaf(i,r=.065):
    z = i*.15
    m = beam(1,0,r)
    v = m.vertices
    v[v[:,0]>.601,0] += R-1.2
    v[np.isclose(v[:,0],.6),0] = R/2
    m.apply_scale([1,1,.375]).apply_transform(trimesh.transformations.rotation_matrix(np.pi/2,[0,0,1]))
    yield 'rib',m.apply_translation([0,0,z])
    yield 'bush',trimesh.creation.annulus(.041,r+.002,height=.06,sections=48).apply_translation([0,R,z])
    yield 'stud',rod(0,z-.074,z+.074,.039).apply_translation([0,R,0])
    # Lacquer wedges meet edge to edge at full spread, stack when closed.
    for j in range(12):
        for k in range(-2,3):
            m = block(k-.5,k+.5,1.29+.21*j,1.5+.21*j,z-.026,z+.026)
            x,y,_ = m.vertices.T
            x *= y*np.tan(.14)/2.5
            # Leave the continuous central stave exposed.
            if k==0:
                continue
            x[:] = np.sign(x)*(.16+(abs(x)-y*np.tan(.14)/5)*(.99*y*np.tan(.14)-.16)/(.8*y*np.tan(.14)))
            role = 'washi' if (j-6)**2+(5*i-k)**2<21 else ('beni','saffron','ai')[(j+abs(i))%3]
            yield role,m


def link(z,hinge):
    yield 'link',beam(1,0).apply_scale([.6,.6,.2]).apply_translation([0,0,z])
    if hinge:
        yield 'knee',rod(L,z-.02,z+.06,.039)


def groups(t):
    for j,site in enumerate(SITES):
        phase = np.pi*t/5+j*.91
        gap = .18+.1*np.cos(phase)
        base = np.broadcast_to(site,(len(t),3))
        for i in range(-4,5):
            a = .26*np.sin(phase)+i*gap
            yield base,a,partial(leaf,i)
            if i==4:
                continue
            # Isosceles triangle on the tip chord, apex on the outward bisector.
            b = a+gap/2
            beta = np.arcsin(R*np.sin(gap/2)/L)
            for h in range(2):
                u = a+h*gap
                tip = base+R*np.column_stack([-np.sin(u),np.cos(u),0*t])
                z = i*.15+.055+.04*h
                yield tip,np.pi/2+b+(1-2*h)*beta,partial(link,z,h==0)


def moving():
    for pos,a,parts in groups(np.zeros(1)):
        for role,m in parts():
            yield role,m.apply_transform(trimesh.transformations.rotation_matrix(a[0],[0,0,1])).apply_translation(pos[0])


def barge():
    for role,m in ukai.boat(0):
        if role in ('sole','strake','seat','transom'):
            yield role,m.apply_transform(trimesh.transformations.rotation_matrix(-np.pi/2,[0,1,0])).apply_translation([7.45,-3.65,0])
    yield from pivot()
    for s in (-1,1):
        for j in range(6):
            x = s*(2.2+j*.54)
            yield 'pole',ukai.rod((x,-3.12,0),(x,-2.1,0),.044)
            yield oval('lamp',[x,-2,0],[.24,.36,.24])
    yield oval('robe',[0,-2.17,.53],[.76,1.03,.54])
    yield oval('obi',[0,-2.21,.53],[.8,.21,.56])
    yield oval('mask',[0,-.94,.91],[.45,.56,.41])
    yield oval('hair',[0,-.58,1.04],[.52,.38,.46])
    for s in (-1,1):
        yield 'sleeve',ukai.rod((s*.48,-1.62,.48),(s*.83,-.96,-.1),.24)
        yield 'hand',ukai.rod((s*.83,-.96,-.1),(0,-.6,0),.14)


def members():
    yield from renritsu.members()
    yield 'water',block(-46,86,-2,0,-40,-12)
    for site in SITES:
        for role,m in barge():
            yield role,m.apply_translation(site)
    yield from moving()
