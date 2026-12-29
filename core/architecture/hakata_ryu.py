"""Hakata Ryū — imagined Japanese dragon regatta, Y up in metres.
Alternating single and paired hinoki links. Pitch waves are prescribed in
world space but exported as parent-relative rotations about actual pegs.
"""
import numpy as np
from trimesh.transformations import rotation_matrix
from . import renritsu, ukai
from .inuyama_tsuru import rail, pin
from .nagoya_enso import beam
from .hikone_kaidan import journal
from .takayama_shishi import oval
from .kigumi import block

L, N = 1.5, 9
SITES = [(18+27*i,5.4,-20-10*j-abs(i)) for j in range(3) for i in range(-2,3)]


def pitches(t,j):
    phase = np.pi*t/5+(j-2)*.78
    k = np.arange(N)[:,None]
    return .12+.47*np.sin(phase)+.54*np.cos(2*phase-.81*k)


def joint(k,r=.065):
    if k%2:
        for z in (-.21,.21):
            yield 'rootfork' if k==1 else 'cheek',rail(L,z,r)
    else:
        yield 'rootrail' if k==0 else 'spine',rail(L,0,r)
    for a in (-.125,.085):
        m = journal(a,a+.04,r+.003,.13)
        m.vertices[:] = m.vertices[:,[1,2,0]]
        yield 'collar',m
    yield from pin(0,r)


def head():
    for s in (-1,1):
        yield 'cheek',beam(0,s*.21).apply_translation([L,0,0])
        yield oval('gold',[1.45,.44,s*.42],[.29,.31,.24])
        yield oval('ink',[1.55,.47,s*.62],[.11,.17,.07])
        yield 'ivory',ukai.rod((1.32,.61,s*.35),(.65,1.48,s*.63),.073)
        yield 'ivory',ukai.rod((.94,1.1,s*.51),(.97,1.53,s*.56),.045)
        yield 'gold',ukai.rod((2.55,.26,s*.34),(2,.16,s*1.37),.029)
        yield oval('ivory',[2.46,-.13,s*.31],[.072,.21,.067])
    yield from pin(L)
    yield oval('jade',[1.44,.08,0],[.67,.64,.61])
    yield oval('jade',[2.16,.18,0],[.69,.29,.46])
    yield oval('beni',[2.07,-.33,0],[.66,.13,.41])
    yield oval('lantern',[2.92,-.24,0],[.31]*3)


def segment(k,color):
    yield from joint(k)
    yield 'saddle',block(.6,.9,.16,.31,-.33,.33)
    yield oval(color,[.75,.39,0],[.62,.29,.62])
    yield 'gold',ukai.rod((.75,.6,0),(.47,1.06,0),.08)
    for s in (-1,1):
        for i in range(3):
            yield oval('gold' if i==1 else color,[.41+.34*i,.21,s*.49],[.21,.26,.116])
    if k==N-1:
        yield from head()


def vessel():
    for role,m in ukai.boat(0):
        if role in ('sole','strake','seat','transom'):
            yield role,m.apply_transform(rotation_matrix(-np.pi/2,[0,1,0])).apply_translation([4.45,-5.4,0])
    for s in (-1,1):
        yield 'cheek',beam(0,s*.21)
        yield 'mast',block(-.16,.16,-5.6,-.16,s*.21-.08,s*.21+.08)
        yield 'stay',ukai.rod((0,-1,s*.29),(-3.25,-4.8,s*1.26),.094)
        for i in range(12):
            x = -7.5+.57*i
            yield 'stile',block(x-.04,x+.04,-4.6,-3.6,s*1.52-.04,s*1.52+.04)
            yield oval('lantern',[x,-3.39,s*1.52],[.17,.25,.17])
        yield 'gilt',block(-7.6,-1.1,-3.82,-3.72,s*1.52-.06,s*1.52+.06)


def fixed():
    yield from renritsu.members()
    yield 'water',block(-50,93,-1,0,-50,-12)
    for site in SITES:
        for role,m in vessel():
            yield role,m.apply_translation(site)


def chains(t):
    for j,site in enumerate(SITES):
        angles = pitches(t,j)
        for k,a in enumerate(angles):
            yield k,site if not k else [L,0,0],a if not k else a-angles[k-1],segment(k,('jade','beni','indigo')[j%3])


def members():
    yield from fixed()
    for k,p,a,parts in chains(np.zeros(1)):
        local = rotation_matrix(a[0],[0,0,1])
        local[:3,3] = p
        frame = frame@local if k else local
        for role,m in parts:
            yield role,m.apply_transform(frame)
