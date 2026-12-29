"""Chichibu Hana — imagined night festival across a pagoda forecourt. Y up, m."""
import numpy as np
import trimesh
from . import sanmon
from .garan import tower, place
from .hida_sandan import saddle
from .kigumi import block

SITES = [(12*i,9+4*k,-39+15*k) for k in range(2) for i in range(-3+k,4-k)]


def turned(profile):
    m = trimesh.creation.revolve(profile,sections=48)
    m.vertices[:] = m.vertices[:,[0,2,1]]*[1,1,-1]
    return m


def collar(r=.21):
    # Close sideways around the captive journal, then bind both ends.
    for side,(_,m) in zip(('west','east'),saddle(r+.005)):
        m.vertices[:] = m.vertices[:,[1,0,2]]*[1,-1,1]
        yield side,m
    for y in (-.3,.3):
        for sign in (-1,1):
            u = .54*sign
            yield 'band',block(u-.04,u+.04,y-.07,y+.07,-.58,.58)
            yield 'band',block(-.5,.5,y-.07,y+.07,u-.04,u+.04)


def spindle(r=.21):
    return turned([(0,-.62),(.36,-.62),(.36,-.41),(r,-.41),(r,.4),(.42,.4),
                   (.42,.68),(r,.68),(r,4),(.72,4),(.72,4.72),(0,4.72)])


def flower(r=.21):
    yield 'spindle',spindle(r)
    yield 'bud',turned([(0,4.72),(.46,4.72),(.58,5.2),(0,6.7)])
    # Twenty scallops, each divided into four gores. Twist the colour stripes.
    for i in range(80):
        a = i*np.pi/40
        for j in range(12):
            m = block(j/12,(j+1)/12,0,.09,0,1)
            u,h,v = m.vertices.T.copy()
            theta = a+v*np.pi/40
            flute = np.sin(10*theta)**2
            radius = .71+u*(4+.6*flute)
            m.vertices[:] = np.column_stack((radius*np.cos(theta),4.42+h-2.3*u+u*u*(.65+.42*flute),radius*np.sin(theta)))
            yield 'gold' if j in (3,11) else ('rose','ivory','scarlet','indigo','scarlet')[(i//4+j//4)%5],m
        if i%4==2:
            rib = block(.7,5.15,-.15,0,-.065,.065)
            t = (rib.vertices[:,0]-.71)/4.6
            rib.vertices[:,1] += 4.42-1.23*t
            rib.vertices[:,[0,2]] = rib.vertices[:,[0,2]] @ [[np.cos(a),np.sin(a)],[-np.sin(a),np.cos(a)]]
            yield 'rib',rib
            x,z = 5.06*np.cos(a),5.06*np.sin(a)
            drop = .5+.48*np.cos(5*a)
            yield 'cord',block(x-.03,x+.03,1.5-drop,3.24,z-.03,z+.03)
            lamp = turned([(0,.53),(.19,.53),(.33,.76),(.33,1.32),(.19,1.5),(0,1.5)])
            yield 'glow',lamp.apply_translation((x,-drop,z))
            for k in range(5):
                y = .79+.12*k-drop
                yield 'ink',turned([(.33,y),(.35,y),(.35,y+.03),(.33,y+.03),(.33,y)]).apply_translation((x,0,z))
            yield 'tassel',block(x-.09,x+.09,-.44-drop,.53-drop,z-.09,z+.09)


def dais(h):
    for s in (-1,1):
        for d in (-1,1):
            x,z = 2*s,2*d
            yield 'ishi',block(x-.66,x+.66,0,.45,z-.66,z+.66)
            yield 'scarlet',block(x-.3,x+.3,.45,h-1.4,z-.3,z+.3)
        yield 'keta',block(-2.8,2.8,h-1.4,h-.9,2*s-.3,2*s+.3)
        yield 'fork',block(s*1.05-.55,s*1.05+.55,h-.9,h-.4,-2.55,2.55)
        yield 'lip',block(-.5,.5,h-.65,h-.4,s*.45-.05,s*.45+.05)
        yield 'seat',block(.74*s-.16,.74*s+.16,h-.4,h+.4,-.5,.5)
    for j in range(20):
        for l,b in ([(-3,-2.3),(-1.7,1.7),(2.3,3)] if j in (2,3,4,15,16,17) else [(-3,3)]):
            yield 'board',block(l,b,2,2.18,-3+j*.3,-2.7+j*.3)
    for role,m in collar():
        yield role,m.apply_translation((0,h,0))


def moving():
    for p in SITES:
        for role,m in flower():
            yield role,m.apply_translation(p)


def members():
    yield from sanmon.members()
    for x in (-31,31):
        yield from place(tower(),x,0,scale=1.18)
    yield 'court',block(-45,45,-.4,0,-46,14)
    for x,h,z in SITES:
        yield from place(dais(h),x,z)
    yield from moving()
