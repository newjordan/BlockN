"""Koromo Yumi — imagined Toyota festival archers, Y up, metres.
A rigid folding stage bow, not elastic bamboo: each half closes a triangle
between its hinge, the moving nock and a shared limb/string tip.
"""
import numpy as np
from trimesh.transformations import rotation_matrix
from . import renritsu, yamahoko
from .inuyama_tsuru import rail, pin
from .hikone_kaidan import journal
from .nagoya_enso import beam, rod
from .kigumi import block
from .takayama_shishi import oval

SITES = [(18+11*i,14,-31+6*np.cos(i*.65)) for i in range(-6,7)]
ARM, GRIP, LIMB, CORD = 1.58, 3.7, 3.25, 3.48


def elbow(r=.065):
    yield 'bicep',rail(ARM,0,r)
    for s in (-1,1):
        a = .085 if s>0 else -.125
        ring = journal(a,a+.04,r+.003,.128)
        ring.vertices[:] = ring.vertices[:,[1,2,0]]+[ARM,0,0]
        yield 'washer',ring
    yield from pin(ARM,r)


def sleeve(r=.065):
    for s in (-1,1):
        yield 'bracer',rail(ARM,.21*s,r)
        for i in range(5):
            x = .35+.21*i
            yield 'gold',block(x,x+.048,-.16,.16,.21*s-.087,.21*s+.087)
    yield from pin(ARM,r)


def nock():
    yield oval('ivory',[0,0,-.42],[.23,.21,.17])
    yield 'gold',block(0,3.72,-.036,.036,-.49,-.41)
    for s in (-1,1):
        yield oval('beni',[.42,s*.085,-.45],[.31,.065,.042])
    yield oval('ink',[3.74,0,-.45],[.25,.12,.09])


def limb():
    yield 'lacquer',rail(LIMB,0)
    yield 'button',rod(LIMB,-.51,.12,.065)
    for i in range(7):
        x = .34+.42*i
        yield 'gold',block(x,x+.08,-.166,.166,-.085,.085)


def groups(t):
    for j,site in enumerate(SITES):
        p = np.broadcast_to(site,(len(t),3))
        draw = 1.88-1.03*np.cos(np.pi*t/5+(j-6)*.84)
        a = np.arccos(draw/(2*ARM))
        hand = p+np.column_stack([draw,t*0,t*0])
        yield p,0,-a,elbow()
        yield p+ARM*np.column_stack([np.cos(a),-np.sin(a),t*0]),0,a,sleeve()
        yield hand,0,None,nock()
        for s in (-1,1):
            base = p+[GRIP,s*.26,0]
            dx = GRIP-draw
            d = np.hypot(dx,.26)
            beta = np.arctan2(.26,dx)
            gamma = np.arccos((d*d+CORD**2-LIMB**2)/(2*d*CORD))
            b = beta+gamma
            c = np.arctan2(CORD*np.sin(b)-.26,CORD*np.cos(b)-dx)
            yield base,0,s*c,limb()
            yield hand,0,s*b,[('cord',block(0,CORD,-.023,.023,-.473,-.427))]


def doll(robe):
    yield 'platform',block(-1.6,1.6,-4.27,-4.02,-1.1,2.1)
    for s in (-1,1):
        yield oval('ink',[s*.55,-3.81,.91],[.56,.24,.42])
        yield oval(robe,[s*.55,-2.88,.91],[.54,1.05,.53])
        yield 'ear',beam(0,s*.21)
        yield 'ear',beam(0,0).apply_translation([GRIP,s*.26,0])
        yield 'peg',rod(GRIP,-.13,.84,.065).apply_translation([0,s*.26,0])
    yield from pin(0)
    yield 'shoulder',block(-.15,.15,-.15,.15,.29,1)
    yield oval(robe,[0,-.89,1],[1.03,1.56,.65])
    yield oval('gold',[0,-1.55,1],[1.04,.24,.68])
    yield oval('ivory',[0,1.05,1],[.72,.82,.66])
    yield oval('ink',[-.12,1.62,1],[.84,.51,.79])
    yield oval('ink',[-.55,2.24,1],[.34,.62,.33])
    yield oval('gold',[-.55,2,1],[.39,.09,.38])
    yield oval('ink',[.46,1.19,.51],[.12,.047,.065])
    yield oval('beni',[.59,.87,.68],[.123,.04,.06])
    yield oval(robe,[1.8,-.18,1.06],[1.93,.4,.45])
    yield oval('ivory',[GRIP,0,.68],[.29,.46,.4])
    yield 'grip',rail(.52,.21).apply_transform(rotation_matrix(np.pi/2,[0,0,1])).apply_translation([GRIP,-.26,0])


def fixed():
    yield from renritsu.members()
    yield 'street',block(-56,95,-.32,0,-45,-12)
    for j,site in enumerate(SITES):
        robe = ('beni','jade','indigo')[j%3]
        for role,m in yamahoko.float_frame(robe):
            if role=='crown':
                break
            yield role,m.apply_translation([site[0],0,site[2]])
        for role,m in doll(robe):
            yield role,m.apply_translation(site)


def members():
    yield from fixed()
    for p,yaw,a,stock in groups(np.zeros(1)):
        frame = rotation_matrix(yaw,[0,1,0])
        if a is not None:
            frame = frame@rotation_matrix(a[0],[0,0,1])
        frame[:3,3] = p[0]
        for role,m in stock:
            yield role,m.apply_transform(frame)
