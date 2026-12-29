"""Nagoya Rei — imagined castle tea salute, metres, Y up, service toward +X.
Twin parallel-motion frames stay plumb while a separately pivoted bust bows.
"""
import numpy as np
import trimesh
from . import renritsu
from .kigumi import block
from .nagoya_enso import beam, rod, L
from .takayama_shishi import oval

SITES = [(18+9*i,4,-26-1.5*abs(i)) for i in range(-6,7)]


def bar(s, upright=False, r=.085):
    m = beam(1,s*(1.28 if upright else 1.48),r)
    if upright:
        m.apply_transform(trimesh.transformations.rotation_matrix(np.pi/2,[0,0,1]))
    else:
        # Extend only the straight grain between the two drilled ends.
        v = m.vertices
        v[v[:,0]>L/2+.001,0] += L
        v[np.isclose(v[:,0],L/2),0] += L/2
    return m


def standard(s,r=.085):
    yield 'stile',bar(s,True,r)
    for y in (0,L):
        for role,a,b,radius in [('pin',1.18,1.58,r),('boss',1.58,1.64,.128),('boss',1.12,1.18,.128)]:
            yield role,rod(0,*sorted((s*a,s*b)),radius).apply_translation([0,y,0])


def arms():
    for s in (-1,1):
        yield 'link',bar(s)
        for i in range(9):
            x = .4+.2*i
            yield 'gold',block(x-.04,x+.04,-.16,.16,min(s*1.56,s*1.57),max(s*1.56,s*1.57))


def tray():
    for s in (-1,1):
        yield from standard(s)
        yield 'palm',block(-.16,.16,1.36,1.47,s*1.28-.1,s*1.28+.1)
    yield 'lacquer',block(-.36,.98,1.47,1.58,-1.57,1.57)
    for s in (-1,1):
        yield 'gold',block(-.36,.98,1.58,1.65,s*1.54-.03,s*1.54+.03)
    for i in range(-2,3):
        for role,a,b,r,outer in [('china',1.58,1.65,.24,None),('china',1.65,2,.2,.25),('tea',1.65,1.94,.2,None)]:
            m = rod(0,a,b,r) if not outer else trimesh.creation.annulus(r_min=r,r_max=outer,height=b-a,sections=48).apply_translation([0,0,(a+b)/2])
            m.vertices[:] = m.vertices[:,[0,2,1]]*[1,1,-1]+[.35,0,i*.56]
            yield role,m


def bust():
    # Bust sits tangent to the transverse waist spindle.
    for i in range(15):
        w = .74-.013*i
        yield ('gold' if i<3 else 'silk'),block(-w,w,.17+i*.14,.31+i*.14,-.87,.87)
    yield 'neck',block(-.22,.22,2.27,2.46,-.24,.24)
    yield oval('face',[.07,2.99,0],[.79,.9,.83])
    yield oval('lacquer',[-.23,3.49,0],[.93,.63,.92])
    yield oval('lacquer',[-.54,4.12,0],[.48,.32,.5])
    yield oval('rouge',[.814,2.69,0],[.05,.051,.15])
    for s in (-1,1):
        yield oval('lacquer',[.806,3,s*.29],[.05,.06,.092])
        yield oval('rouge',[.72,2.85,s*.44],[.05,.072,.13])
        yield oval('gold',[-.35,3.63,s*.88],[.18,.16,.094])


def groups(t):
    for i,site in enumerate(SITES):
        bow = np.sin(np.pi*(t/5-i/13))**4
        angle = np.radians(15-37*bow)
        base = np.broadcast_to(site,(len(t),3))
        yield base,-.435*bow,bust
        for y in (0,L):
            yield base+[0,y,0],angle,arms
        yield base+2*L*np.column_stack([np.cos(angle),np.sin(angle),0*t]),None,tray


def moving():
    for pos,a,parts in groups(np.array([0.])):
        for role,m in parts():
            if a is not None:
                m.apply_transform(trimesh.transformations.rotation_matrix(a[0],[0,0,1]))
            yield role,m.apply_translation(pos[0])


def dais():
    yield "obi",block(-.71,.71,-.85,-.54,-.87,.87)
    yield "obi",block(-.32,.32,-.54,-.17,-.87,.87)
    yield "hip",rod(0,-.87,.87,.17)
    for s in (-1,1):
        yield from standard(s)
        yield 'post',block(-.16,.16,-4,-.16,s*1.28-.08,s*1.28+.08)
        yield 'hip',rod(0,-1.12,-.87,.13).apply_translation([0,0,0 if s<0 else 1.99])
    for i in range(21):
        w = 1.09-.015*i
        yield 'robe',block(-w,w,-4+i*.15,-3.85+i*.15,-1.11,1.11)
    for i in range(30):
        x = -4.5+.3*i
        yield 'board',block(x,x+.3,-4.22,-4,-4,4)
    for x in range(-4,5,2):
        yield 'joist',block(x-.15,x+.15,-4.5,-4.22,-4,4)
        for z in (-3,0,3):
            yield 'pile',block(x-.18,x+.18,-6,-4.5,z-.18,z+.18)


def members():
    yield from renritsu.members()
    yield 'water',block(-43,79,-2.4,-2,-42,-12)
    for site in SITES:
        for role,m in dais():
            yield role,m.apply_translation(site)
    yield from moving()
