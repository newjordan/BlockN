"""Chahakobi — giant tea dolls on the Nagoya audience pier. Y up, metres."""
import numpy as np
import trimesh
from . import renritsu
from .aizu_hasu import lug
from .hikone_kaidan import journal
from .kigumi import block
from .takayama_shishi import oval

SITES = [(20+6*i,2.3,-21) for i in range(-7,8)]
RADIUS = .5
AXLES = (-.82,.82)


def wheels(p=.08):
    yield 'shaft',journal(-.9,.9,.15)
    for s in (-1,1):
        # Reshape concentric loops into a through-mortised square drive end.
        m = journal(-.1,.1,.08,.4)
        v = m.vertices
        outer = abs(v[:,1:]).max(1)>.39
        inner = v[~outer,1:]
        center = 1.14+p/2
        v[~outer,1:] = inner*(p/2)/abs(inner).max(1)[:,None]+[center,0]
        v[outer,1:] = v[outer,1:]*[.5,.25]+[1.1,0]
        v[:] = v[:,[1,0,2]]*[s,-s,1]
        yield 'drive',m
        m = trimesh.creation.annulus(r_min=.1,r_max=RADIUS,height=.24,sections=96)
        v = m.vertices
        bore = np.linalg.norm(v[:,:2],axis=1)<.2
        v[bore,:2] *= .1/abs(v[bore,:2]).max(1)[:,None]
        v[:] = v[:,[2,0,1]]+[s*1.02,0,0]
        yield 'wheel',m
        yield 'cotter',block(s*center-p/2,s*center+p/2,-.29,.29,-p/2,p/2)


def doll():
    for z in AXLES:
        for s in (-1,1):
            yield 'hanger',lug(.68*s,.14,.155,.23,.56,1).apply_translation([0,0,z])
    yield 'chassis',block(-1.26,1.26,.56,.73,-1.38,1.38)
    for i in range(13):
        w = 1.22-.038*i
        yield ('obi' if 6<=i<=8 else 'kimono'),block(-w,w,.73+.16*i,.89+.16*i,-.84,.84)
    yield 'neck',block(-.25,.25,2.81,3.14,-.25,.25)
    yield oval('face',[0,3.59,-.09],[.75,.78,.69])
    yield oval('lacquer',[0,4.03,.13],[.84,.55,.76])
    yield oval('lacquer',[0,4.62,.33],[.4,.27,.39])
    yield oval('lip',[0,3.29,-.73],[.15,.04,.04])
    for s in (-1,1):
        yield oval('lacquer',[s*.26,3.61,-.74],[.09,.05,.05])
        yield 'sleeve',block(s*1.1-.24,s*1.1+.24,1.48,2.65,-1.68,.38)
        yield 'hand',block(s*1.1-.13,s*1.1+.13,2.22,2.47,-2.04,-1.68)
    yield 'tray',block(-1.33,1.33,2.47,2.58,-2.45,-1.71)
    for x in (-.74,0,.74):
        for role,y,h,r in [('porcelain',2.62,.08,.28),('matcha',2.8,.28,.23)]:
            yield role,trimesh.creation.cylinder(radius=r,height=h).apply_transform(
                [[1,0,0,x],[0,0,1,y],[0,-1,0,-2.08],[0,0,0,1]])
        m = journal(-.16,.16,.23,.28)
        m.vertices[:] = m.vertices[:,[2,0,1]]+[x,2.82,-2.08]
        yield 'porcelain',m


def moving():
    for site in SITES:
        for role,m in doll():
            yield role,m.apply_translation(site)
        for z in AXLES:
            for role,m in wheels():
                yield role,m.apply_translation(np.add(site,[0,0,z]))


def members():
    yield from renritsu.members()
    yield 'water',block(-30,70,-2.3,-2,-37,-12)
    for x in range(-25,66,3):
        for z in range(-33,-16,4):
            yield 'pile',block(x-.23,x+.23,-2,1,z-.23,z+.23)
        yield 'bent',block(x-.25,x+.25,1,1.4,-34,-16)
    for z in range(-34,-15):
        yield 'rail',block(-26,66,1.4,1.68,z-.1,z+.1)
    for i in range(368):
        x = -26+i*.25
        yield 'board',block(x,x+.25,1.68,1.8,-34.2,-15.8)
    for x,_,_ in SITES:
        for i in range(9):
            a = x-2.25+i*.5
            yield 'tatami',block(a,a+.49,1.8,1.88,-34,-31)
        for j in range(-2,3):
            yield 'cushion',block(x+j*.86-.36,x+j*.86+.36,1.88,2,-33.4,-32.6)
    yield from moving()
