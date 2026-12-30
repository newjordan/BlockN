"""Gion Aya — conjectural Kyoto brocade floats. Metres, Y up.
Elastic warp display: prescribed shed dwell, no cloth take-up or drive train.
"""
import numpy as np
from trimesh.transformations import rotation_matrix
from . import yamahoko, machiya
from .garan import place
from .jokamachi import stock
from .kigumi import block, sori
from .woolhall import cut_stock

SITES = [(10*i,13,-.09*i*i) for i in range(-8,9)]


def frame(s,w=.11):
    a = w+.006
    for y in (-1.9,1.9):
        yield 'heald',cut_stock([-2.85,-2.5-a,-2.5+a,2.5-a,2.5+a,2.85],
                               [y-.12,y+.12],[-.19,-a,a,.19],
                               lambda i,j,k: k!=1 or i%2==0)
    for i in range(10):
        x = .4*i-1.8+.1*s
        yield 'eye',cut_stock([x-.066,x-.038,x+.038,x+.066],[-1.78,-.07,.07,1.78],
                              [-.036,.036],lambda i,j,k: (i,j)!=(1,1))


def shuttle():
    for s in (-1,1):
        yield 'boat',block(-.38,.38,-.092,.092,.11*s-.03,.11*s+.03)
        nose = block(0,.22,-.092,.092,-.14,.14)
        nose.vertices[:,2] *= 1-4*nose.vertices[:,0]
        nose.vertices[:,0] = s*(.38+nose.vertices[:,0])
        if s<0:
            nose.invert()
        yield 'boat',nose
    yield 'spool',block(-.38,.38,-.075,.075,-.08,.08)


def groups(t):
    for j,site in enumerate(SITES):
        phase = np.pi*t/5+.55*(j-8)
        lift = .85*np.clip(3*np.cos(phase),-1,1)
        travel = 3.42*np.clip(1.45*np.sin(phase),-1,1)
        zero = 0*t
        yield site+np.column_stack([travel,zero,zero-1]),0,None,shuttle()
        for s in (-1,1):
            yield site+np.column_stack([zero,s*lift,zero+s*.3]),0,None,frame(s)
            for d in (-1,1):
                run = 2.2-d*s*.3
                p = np.broadcast_to(np.array(site)+[0,0,d*2.2],(len(t),3))
                length = np.hypot(run,lift)
                threads = []
                for i in range(10):
                    u = d*(.4*i-1.8+.1*s)
                    threads.append(('beni' if s<0 else 'gold',block(0,1,-.017,.017,u-.017,u+.017)))
                yield p,d*np.pi/2,np.arctan2(s*lift,run),threads,np.column_stack([length,zero+1,zero+1])


def pavilion(robe):
    for role,m in yamahoko.float_frame(robe):
        yield role,m
        if role=='crown':
            break
    for x in (-.93,.93):
        yield 'sleeper',block(x-.16,x+.16,9.99,10.23,-2.4,2.4)
    for z in (-2.2,2.2,-.3,.3):
        yield 'tie',block(-2.85,2.85,10.23,10.42,z-.19,z+.19)
        for x in (-2.5,2.5):
            yield 'guide',block(x-.11,x+.11,10.42,16,z-.11,z+.11)
        yield 'tie',block(-2.85,2.85,16,16.24,z-.19,z+.19)
        if abs(z)>2:
            yield 'beam',block(-2.39,2.39,12.84,13.16,z-.14,z+.14)
    for x in (-2.5,2.5):
        yield 'girder',block(x-.18,x+.18,16.24,16.5,-2.9,2.9)
    yield from sori(3.65,3.15,3,2.1,16.42)
    yield 'gilt',block(-.85,.85,18.52,18.91,-.19,.19)


def fixed():
    yield 'street',block(-90,90,-.25,0,-13,29)
    for j,(x,_,z) in enumerate(SITES):
        yield from place(pavilion(('jade','indigo','beni')[j%3]),x,z)
        yield from place(stock(machiya,j,(7.9,6,18),loft=True,variation=.7,shutters='open'),x,18)


def members():
    yield from fixed()
    for p,yaw,a,parts,*scale in groups(np.zeros(1)):
        mat = rotation_matrix(yaw,[0,1,0])
        if a is not None:
            mat = mat@rotation_matrix(a[0],[0,0,1])@np.diag([*scale[0][0],1])
        mat[:3,3] = p[0]
        for role,m in parts:
            yield role,m.apply_transform(mat)
