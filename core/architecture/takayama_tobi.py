"""Takayama Tobi — imagined flying karakuri procession. Metres, Y up.
Mirrored trapezes meet at zero speed; outward-facing palm slots permit
lateral release without opening a closed ring. Prescribed, not ballistic.
"""
import numpy as np
from trimesh.transformations import rotation_matrix
from . import renritsu, yamahoko
from .nagoya_enso import beam, rod
from .kigumi import block
from .takayama_shishi import oval

SITES = [(18+12*i,18,-25-1.6*abs(i)) for i in range(-7,8)]
INKS = ('indigo','jade','beni')
SPAN, HAND, DROP = 2.8,.85,3.6


def swing(r=.085):
    for z in (-.72,.72):
        arm = beam(1,z,r)
        arm.vertices[arm.vertices[:,0]>.61,0] += DROP-1.2
        arm.vertices[np.isclose(arm.vertices[:,0],.6),0] = DROP/2
        yield 'hinoki',arm
    yield 'grip',rod(DROP,-.82,.82,r)
    for z in (-.89,.82):
        yield 'button',rod(DROP,z,z+.07,.134)


def bearing(r=.085):
    for z in (-1,1):
        yield 'socket',beam(0,z,r)
    yield 'peg',rod(0,-1.1,1.1,r)
    for z in (-1.17,1.1):
        yield 'button',rod(0,z,z+.07,.134)


def flyer(color):
    yield oval(color,[0,-2,0],[.65,.76,.44])
    yield oval('gold',[0,-2.25,0],[.66,.16,.45])
    yield oval('ivory',[0,-1,0],[.49,.56,.46])
    yield oval('ink',[0,-.69,.07],[.56,.37,.51])
    yield oval('beni',[0,-.4,.07],[.27,.18,.27])
    for s in (-1,1):
        x = s*HAND
        yield oval('ink',[s*.18,-1,-.42],[.084,.045,.045])
        yield oval('beni',[s*.25,-1.15,-.36],[.066,.05,.044])
        yield oval(color,[s*.38,-2.79,0],[.28,.58,.31])
        yield oval('ivory',[s*.46,-3.25,-.11],[.23,.15,.36])
        yield oval(color,[s*.69,-1.65,0],[.38,.35,.34])
        yield 'lacquer',block(x-.13,x+.13,-1.44,-.18,-.12,.12)
        for y in (-.18,.085):
            yield 'gold',block(x-.18,x+.18,y,y+.095,-.14,.14)
        a,b = sorted((x-s*.18,x-s*.095))
        yield 'gold',block(a,b,-.085,.085,-.14,.14)


def groups(t):
    for j,site in enumerate(SITES):
        wave = np.sin(np.pi*t/5+.67*(j-7))
        tilt = np.arcsin((HAND-SPAN)/DROP)+.86*wave**2
        for s in (-1,1):
            p = np.broadcast_to(np.array(site)+[s*SPAN,0,0],(len(t),3))
            yield p,0,s*tilt-np.pi/2,swing()
        dx = np.sign(wave)*(SPAN+DROP*np.sin(tilt)-HAND)
        yield site+np.column_stack([dx,-DROP*np.cos(tilt),0*t]),0,None,flyer(INKS[j%3])


def tower(color):
    for role,m in yamahoko.float_frame(color):
        yield role,m
        if role=='crown':
            break
    for s in (-1,1):
        x = s*SPAN
        for role,m in bearing():
            yield role,m.apply_translation([x,18,0])
        for z in (-1,1):
            u = s*.93
            yield 'mast',block(u-.13,u+.13,9.99,18.16,z-.13,z+.13)
            for a,b in ((-.8,.8),(1.06,2.64),(2.96,3.66)):
                if a<0 and s<0:
                    continue
                lo,hi = sorted((s*a,s*b))
                yield 'lacquer',block(lo,hi,17.84,18.16,z-.08,z+.08)
            for i in range(9):
                yield 'gilt',block(u-.15,u+.15,10.3+i*.87,10.4+i*.87,z-.15,z+.15)
            yield oval('lantern',[s*3.41,17.52,z],[.21,.34,.21])
        yield 'gold',block(-3.72,3.72,18.16,18.31,s-.17,s+.17)
    for i in range(-9,10):
        x = i*.39
        yield 'spar',block(x-.07,x+.07,18.31,18.45,-1.49,1.49)
        yield color if i%2 else 'silk',block(x-.195,x+.195,18.45,18.54,-1.52,1.52)


def fixed():
    yield from renritsu.members()
    yield 'street',block(-74,110,-.32,0,-45,-12)
    for j,(x,_,z) in enumerate(SITES):
        for role,m in tower(INKS[j%3]):
            yield role,m.apply_translation([x,0,z])


def members():
    yield from fixed()
    for p,_,a,stock in groups(np.zeros(1)):
        frame = rotation_matrix(0 if a is None else a[0],[0,0,1])
        frame[:3,3] = p[0]
        for role,m in stock:
            yield role,m.apply_transform(frame)
