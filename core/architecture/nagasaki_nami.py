"""Nagasaki Nami — imagined Kunchi wave theatre below a mountain shrine.
Y up, metres. Prescribed vertical strokes; sliding guides over open pits.
"""
import numpy as np
from trimesh.transformations import rotation_matrix
from . import yomeimon
from .hikone_kaidan import journal
from .inuyama_tsuru import rail
from .nagoya_enso import rod
from .kigumi import block
from .woolhall import cut_stock
from .takayama_shishi import oval
from .akita import rod as spar

LANES = (-25,-32,-39)
L = 3.6


def fork(r=.085):
    for s in (-1,1):
        m = journal(.31*s-.09,.31*s+.09,r+.003,.4)
        v = m.vertices
        v[:] = v[:,[1,2,0]]
        rim = np.max(abs(v[:,:2]),axis=1)>.39
        v[rim,:2] *= .45
        v[rim&(v[:,1]<-.179),1] = -.7
        yield 'cheekpin',m
    yield 'pole',block(-.18,.18,-8.7,-.7,-.4,.4)
    yield 'axle',rod(0,-.4,.4,r)
    for z in (-.46,.4):
        yield 'button',rod(0,z,z+.06,.14)


def guide(w=.18):
    yield 'runner',cut_stock([-.62,-w-.008,w+.008,.62],[-.23,0],[-.95,-.41,.41,.95],
                             lambda i,j,k:(i,k)!=(1,1))
    for z in (-.54,.54):
        yield 'shoe',block(-.55,.55,-.65,-.23,z-.09,z+.09)


def vertebra(i,r=.085):
    yield 'bone',rail(L,.1*(-1)**i,r)
    for j in range(5):
        x = .8+j*.5
        radius = (.76-.053*(j-2)**2)*min(1,.5+.13*i)
        for k in range(16):
            a = k*np.pi/8
            tile = block(x-.25,x+.25,radius,radius+.08,-.198*radius,.198*radius)
            yield ('gold','jade','sea','jade')[(j+k)%4],tile.apply_transform(rotation_matrix(a,[1,0,0]))
        for s in (-1,1):
            yield 'rib',block(x-.052,x+.052,*sorted([s*.16,s*radius]),.1*(-1)**i-.05,.1*(-1)**i+.05)
        yield 'flame',spar((x,radius+.08,0),(x-.36,radius+.56,0),.082)


def head():
    yield oval('jade',[.82,.48,0],[1.2,1.25,1.24])
    for s in (-1,1):
        yield oval('flame',[2.16,.52*s,0],[1.34,.35,.92])
        yield oval('ivory',[1.29,.93,s],[.45,.46,.27])
        yield oval('ink',[1.45,.96,1.21*s],[.18,.24,.12])
        yield 'gold',spar((.72,1,.58*s),(-.43,2.74,s),.14)
        yield 'gold',spar((.16,1.85,.8*s),(.45,2.66,1.1*s),.095)
        yield 'gold',spar((3,.62,.42*s),(1,-1,2.33*s),.049)
        for j in range(6):
            yield 'ivory',spar((1.9+.23*j,.33,.5*s),(1.9+.23*j,-.06,.5*s),.068)


def groups(t):
    for lane,z in enumerate(LANES):
        phase = np.arange(25)[:,None]*np.pi/4-t*np.pi/5+lane*2
        y = 1.2+2*np.sin(phase)
        dy = np.diff(y,axis=0)
        dx = np.sqrt(L**2-dy**2)
        x = -41+np.vstack([0*t,dx.cumsum(axis=0)])
        for i in range(25):
            p = np.column_stack([x[i],y[i],z+0*t])
            yield p,0,None,fork() if i<24 else [*fork(),*head()]
            foot = p.copy()
            foot[:,1] = -4.57
            if i:
                yield foot,0,None,guide()
            if i<24:
                yield p,0,np.arctan2(dy[i],dx[i]),vertebra(i)


def fixed():
    yield from yomeimon.members()
    for z in LANES:
        for role,m in guide():
            yield role,m.apply_translation([-41,-4.57,z])
        for s in (-1,1):
            a,b = sorted([z+s*.66,z+s*3.5])
            yield 'stringer',block(-47,47,-5.52,-4.98,a,b)
            for j in range(-94,94):
                yield 'deck',block(j/2,j/2+.495,-4.98,-4.8,a,b)
            for x in range(-46,47,4):
                yield 'pier',block(x-.26,x+.26,-10,-5.52,z+s*2-.26,z+s*2+.26)
    yield 'apron',block(-47,47,-5.52,-4.8,-21.5,-10.4)


def members():
    yield from fixed()
    for p,_,a,stock in groups(np.zeros(1)):
        frame = rotation_matrix(0 if a is None else a[0],[0,0,1])
        frame[:3,3] = p[0]
        for role,m in stock:
            yield role,m.apply_transform(frame)
