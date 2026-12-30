"""Handa Cha — imagined bowing tea dolls. Metres, Y up, facing +X.
Twin four-bars share four long pegs. The back rockers carry the doll;
the two upper couplers cantilever the lacquer tray without pitching it.
"""
import numpy as np
from trimesh.transformations import rotation_matrix
from . import renritsu, yamahoko
from .inuyama_tsuru import rail
from .hikone_kaidan import journal
from .nagoya_enso import rod
from .kigumi import block
from .takayama_shishi import oval

SITES = [(18+10*i,12,-25-1.9*abs(i)) for i in range(-7,8)]
PITCH, HEIGHT = 1.55, 2.55


def crossbar(r=.065):
    for s in (-1,1):
        yield 'coupler',rail(PITCH,s*1.22,r)
    for x in (0,PITCH):
        yield 'peg',rod(x,-1.31,1.31,r)
        for s in (-1,1):
            ring = journal(1.09,1.13,r+.003,.132)
            ring.vertices[:] = ring.vertices[:,[1,2,0]]+[x,0,0]
            yield 'spacer',ring.apply_translation([0,0,(s-1)*1.11])
            yield 'button',rod(x,s*1.36-.05,s*1.36+.05,.117)


def rocker(r=.065):
    for s in (-1,1):
        yield 'rocker',rail(HEIGHT,s,r)
        for i in range(8):
            x = .36+.25*i
            yield 'gold',block(x,x+.052,-.165,.165,s-.085,s+.085)


def server(robe):
    yield from rocker()
    yield oval(robe,[1.27,0,0],[1.25,.79,.99])
    yield oval('gold',[.84,0,0],[.22,.8,.97])
    yield oval('ivory',[2.56,0,0],[.5,.31,.35])
    yield oval('ivory',[3.34,0,0],[.83,.69,.71])
    yield oval('ink',[3.78,.22,0],[.62,.8,.81])
    yield oval('ink',[4.27,.67,0],[.51,.36,.42])
    yield oval('beni',[4.05,.67,0],[.1,.41,.47])
    for s in (-1,1):
        yield oval('ink',[3.37,-.63,s*.28],[.046,.057,.128])
        yield oval('beni',[3.17,-.59,s*.33],[.08,.053,.13])
    yield oval('beni',[2.99,-.62,0],[.05,.055,.16])


def offering():
    yield from crossbar()
    for s in (-1,1):
        yield 'handle',block(1.71,3.6,-.14,.14,s*1.22-.08,s*1.22+.08)
        yield oval('ivory',[1.91,.02,s*1.22],[.23,.19,.15])
        yield 'lacquer',block(2,3.7,.24,.36,s*1.32-.04,s*1.32+.04)
    yield 'lacquer',block(2,3.7,.14,.24,-1.36,1.36)
    for z in (-.79,0,.79):
        for role,a,b,r,outer in [('gold',.24,.3,.34,None),('ivory',.3,.36,.265,None),
                                 ('ivory',.36,.81,.223,.265),('jade',.36,.73,.222,None),
                                 ('gold',.81,.84,.223,.265)]:
            cup = journal(a,b,r,outer)
            cup.vertices[:] = cup.vertices[:,[2,0,1]]+[2.85,0,z]
            yield role,cup


def groups(t):
    for j,site in enumerate(SITES):
        p = np.broadcast_to(site,(len(t),3))
        angle = 1.18-.39*np.cos(np.pi*t/5+(j-7)*.77)
        yield p,0,angle,server(('indigo','jade','beni')[j%3])
        yield p+[PITCH,0,0],0,angle,rocker()
        yield p+HEIGHT*np.column_stack([np.cos(angle),np.sin(angle),0*t]),0,None,offering()


def pedestal():
    yield from crossbar()
    yield 'platform',block(-1.9,1.9,-2.27,-2.02,-1.65,1.65)
    for s in (-1,1):
        yield 'stile',block(.22,1.33,-2.02,-.16,s*1.22-.08,s*1.22+.08)
        yield oval('indigo',[-.42,-1,s*.48],[.69,1.11,.46])


def fixed():
    yield from renritsu.members()
    yield 'street',block(-62,98,-.32,0,-46,-12)
    for j,site in enumerate(SITES):
        for role,m in yamahoko.float_frame(('indigo','jade','beni')[j%3]):
            if role=='crown':
                break
            yield role,m.apply_translation([site[0],0,site[2]])
        for role,m in pedestal():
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
