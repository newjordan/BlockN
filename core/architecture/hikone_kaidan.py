"""Hikone Kaidan — speculative retracting sortie stairs. Metres, Y up."""
import numpy as np
import trimesh
from .garan import place, slope
from .kigumi import block, mitesaki, sori, wedged_bent
from .renritsu import turret
from .tenshukaku import members as keep

BAYS = [(x,5.75,0) for x in range(-27,28,9)]


def journal(a,b,r,outer=None):
    if outer is None:
        m = trimesh.creation.cylinder(radius=r,height=b-a,sections=48)
    else:
        m = trimesh.creation.annulus(r_min=r,r_max=outer,height=b-a,sections=48)
        if outer>.3:
            # Flat seats for the standing blocks and the two stringer roots.
            v = m.vertices[:,:2]
            mask = np.linalg.norm(v,axis=1)>.3
            v[mask] *= outer/abs(v[mask]).max(axis=1)[:,None]
    m.vertices[:] = m.vertices[:,[2,0,1]]+[.5*(a+b),0,0]
    return m


def fixed(r=.15):
    yield 'spindle',journal(-2,2,r)
    for s in (-1,1):
        x = s*1.62
        yield 'pillow',journal(x-.2,x+.2,r,.4)
        yield 'pier',block(x-.2,x+.2,-5.75,-.4,-.4,.4)
        yield 'stop',journal(s*1.89-.07,s*1.89+.07,r,.24)


def flight(r=.15):
    yield 'drum',journal(-1.14,1.14,r+.004,.25)
    for s in (-1,1):
        x = s*1.27
        yield 'boss',journal(x-.13,x+.13,r+.004,.36)
        yield slope('string',x-.13,x+.13,-7.68,-.36,lambda x,z:.75*z+.0625,.55)
    for i in range(23):
        z,y = -.25-i/3,-i/4
        yield 'tread',block(-1.14,1.14,y-.1,y,z-1/3,z)
        yield 'nose',block(-1.14,1.14,y-.1,y,z-1/3-.025,z-1/3)


def moving():
    for x,y,z in BAYS:
        for role,m in flight():
            yield role,m.apply_translation([x,y,z])


def muster():
    for x,y,z in BAYS:
        yield "lip",block(x-1.12,x+1.12,5.84,6,.27,.53)
        for role,m in fixed():
            yield role,m.apply_translation([x,y,z])
        for s in (-1,1):
            for i in range(11):
                u = x+s*(2.1+i*.22)
                yield 'rail',block(u-.045,u+.045,6,7.1,.35,.44)
            u = x+s*3.22
            yield 'rail',block(u-1.28,u+1.28,7.1,7.23,.3,.49)
    for x in np.arange(-31.5,32,4.5):
        for z in (1.6,7.6):
            yield 'pier',block(x-.28,x+.28,0,5.42,z-.28,z+.28)
        yield 'joist',block(x-.23,x+.23,5.42,5.84,.28,8.8)
        yield from place(wedged_bent(3,0,6,15),x,4.6,1)
        for s in (-1,1):
            yield from mitesaki(x,15,4.6+3*s,s)
    for i in range(33):
        z = .53+i*.25
        yield 'board',block(-32,32,5.84,6,z,z+.25)
    for z in (.4,8.8):
        yield 'keta',block(-32,32,16.8,17.2,z-.23,z+.23)
    yield from place(sori(34,5.8,5.6,3.6,17.2,9),0,4.6)
    yield 'ridge',block(-28.6,28.6,20.8,21.3,4.4,4.8)


def members():
    yield 'lake',block(-56,56,-2,-1,-24,47)
    yield 'court',block(-47,47,-1,0,-12,39)
    yield 'bank',block(-46,46,0,6,8.78,38)
    for x,stock in [(-32,turret(-1,False,3)),(0,keep()),(32,turret(1,False,3))]:
        for role,m in place(stock,x,24):
            yield role,m.apply_translation([0,6,0])
    yield from muster()
    yield from moving()
