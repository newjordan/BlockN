"""Tsuji-mawashi rehearsal court. Metres Y up; locked wheels slide, not roll."""
from math import pi, cos, sin, tan
import numpy as np
from trimesh.transformations import rotation_matrix
from . import yamahoko
from .woolhall import block, cut_stock

SITES = [(13*i+2*(j%2),0,12*j) for j in range(-1,2) for i in range(-2,3)]
DYES = ('scarlet','indigo','jade','purple','flame')


def beds(draft=.025):
    """Two cross axles pierce both runners. Eight vertical faces flare in pairs."""
    xs = [-2.24,-1.38,-1.22,-1.10,-.94,.94,1.10,1.22,1.38,2.24]
    ys = [.68,.84,1.16,1.42]
    zs = [-3,-2.16,-2.06,-1.94,-1.84,1.84,1.94,2.06,2.16,3]
    def draw(m):
        v = m.vertices
        mask = np.isclose(abs(abs(v[:,0])-1.16),.06)
        v[mask,0] += draft*np.sign(abs(v[mask,0])-1.16)*np.sign(v[mask,0])*(v[mask,1]-1)
        return m
    for a in (1,5):
        yield 'runner',draw(cut_stock(xs[a:a+4],ys,zs,lambda i,j,k:
            not (j==1 and k%4!=0 or i==1 and k in (2,6))))
        yield 'riser',block(xs[a],xs[a+3],1.42,1.88,-1.8,1.8)
        yield 'axle',draw(cut_stock(xs,ys[1:3],zs[a:a+4],lambda i,j,k: k!=1 or i not in (2,6)))
        for b in (2,6):
            yield 'drawkey',draw(block(xs[b],xs[b+1],.53,1.55,zs[a+1],zs[a+2]))
    for j in range(-6,7):
        yield 'joist',block(-1.95,1.95,1.88,2.08,.27*j-.13,.27*j+.13)


def wheel(x,z):
    # Sixteen sectors; map the inner polygon onto the four flats of the axle.
    for i in range(16):
        angle = (i+.5)*pi/8
        for role,a,b,w in [('hub',.16,.36,.23),('spoke',.36,.86,.07),('felloe',.86,1,.15)]:
            m = block(-w,w,a,b,-1,1)
            v = m.vertices
            v[:,2] *= v[:,1]*tan(pi/16) if role!='spoke' else .05
            v[:,1:] *= cos(pi/16)
            m.apply_transform(rotation_matrix(angle,[1,0,0]))
            if role=='hub':
                v = m.vertices
                inner = np.linalg.norm(v[:,1:],axis=1)<.25
                v[inner,1:] *= .16/np.max(abs(v[inner,1:]),axis=1)[:,None]
            yield role,m.apply_translation([x,1,z])


def hoko(i):
    yield from beds()
    for x in (-1.91,1.91):
        for z in (-2,2):
            yield from wheel(x,z)
    dye = DYES[i%5]
    for role,m in yamahoko.float_frame(dye):
        if m.bounds[0,1]>=2.079 and m.bounds[0,1]<11.69:
            yield role,m
    top = 21+i%3
    yield 'mast',block(-.11,.11,11.7,top,-.11,.11)
    for j in range(17):
        h = top-.6-.38*j
        yield 'gilt',block(-.14,.14,h,h+.07,-.14,.14)
        for s in (-1,1):
            length = .35+1.2*sin(pi*j/16)
            for k in range(9):
                a,b = sorted([s*(.14+length*r/9) for r in (k,k+1)])
                m = block(a,b,h-.14,h+.07,-.018,.018)
                v = m.vertices
                v[:,1] -= .27*abs(v[:,0])**2
                v[:,2] += .13*np.sin(5*(abs(v[:,0])-.14))
                yield 'gilt' if k==8 else dye if j%3 else 'silk',m
    for j in range(9):
        w = .13+.29*sin(pi*j/8)
        yield 'gilt',block(-w,w,top+.13*j,top+.13*(j+1),-w,w)


def turns(t,i):
    # Three separate rope pulls, with rest between them.
    u = np.clip((t[:,None]-.25*(i%5)-3*np.arange(3))/2,0,1)
    return pi/6*(u*u*(3-2*u)).sum(1)


def members():
    yield 'street',block(-34,34,-.4,-.055,-19,17)
    for x,_,z in SITES:
        for j in range(-45,46):
            yield 'bamboo',block(x-1+.1*j-.049,x-1+.1*j+.049,-.055,0,z-6,z+3)
    for i,(x,_,z) in enumerate(SITES):
        for role,m in hoko(i):
            yield role,m.apply_translation([x,0,z-2])
