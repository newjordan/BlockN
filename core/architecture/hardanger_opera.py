"""Hardanger fjord opera, speculative stave halls with balanced oak soundboards. Y up."""
import numpy as np
import trimesh
from .kigumi import block
from .woolhall import brace, cut_stock


def rotor(draw=0):
    """Twin through spars pinned to a common trunnion; equal-density static trim."""
    centers = (-4,4)
    xs = [x+d for x in centers for d in (-.21,-.07,.07,.21)]
    yield 'axle',cut_stock([-6,*xs,6],[-.5,-.18,.18,.5],[-.5,-.07,.07,.5],
                           lambda i,j,k: not (i in (2,6) and k==1 or 1<=i<=7 and i!=4 and j==1))
    moving = []
    for x in centers:
        spar = cut_stock([-.21,-.07,.07,.21],[-.18,.18],[-2.5,-.07,.07,3.5],
                         lambda i,j,k: i!=1 or k!=1)
        moving.append(('spar',spar.apply_translation([x,0,0])))
        yield 'trenail',block(x-.07,x+.07,draw-.66,draw+.66,-.07,.07)
        journal = trimesh.creation.cylinder(.39,height=1.2,sections=32)
        journal.apply_transform(trimesh.transformations.rotation_matrix(np.pi/2,[0,1,0]))
        yield 'journal',journal.apply_translation([np.sign(x)*6.6,0,0])
    for j in range(12):
        z = .5+j*.25
        moving.append(('reflector' if j%3 else 'gold',block(-5.8,5.8,.18,.26,z,z+.249)))
    # A pair of rear slabs straddles the spars. Solve sum(V*y)=sum(V*z)=0.
    _,my,mz = sum(m.volume*m.center_mass for _,m in moving)
    total = mz/(2*11.6*1.)
    diff = -my/(11.6*(.18+total/2))
    assert total>abs(diff)
    yield from moving
    yield 'ballast',block(-5.8,5.8,.18,.18+(total+diff)/2,-2.5,-1.5)
    yield 'ballast',block(-5.8,5.8,-.18-(total-diff)/2,-.18,-2.5,-1.5)


def bearing():
    ring = trimesh.creation.annulus(.395,.8,height=1,sections=32)
    p = ring.vertices[:,:2]
    outer = np.linalg.norm(p,axis=1)>.6
    p[outer] *= .8/np.abs(p[outer]).max(1)[:,None]
    return ring.apply_transform(trimesh.transformations.rotation_matrix(np.pi/2,[0,1,0]))


def canopy(r,h,length):
    for s in (-1,1):
        for j in range(-length,length):
            rib = block(0,r,h-.36,h,j,j+.24)
            rib.vertices[:,1] -= rib.vertices[:,0]
            if s<0:
                rib.apply_transform(np.diag([-1,1,-1,1])).apply_translation([0,0,2*j+.24])
            yield 'rib',rib
            for k in range(2*r):
                a,b = sorted([s*k*.5,s*(k+1)*.5])
                m = block(a,b,h,h+.18,j,j+1)
                m.vertices[:,1] -= abs(m.vertices[:,0])
                yield 'tar' if (j+2*k)%5 else 'slate',m
        for k in range(7):
            z = s*(length-.3+k*.32)
            yield 'dragon',block(-.23,.23,h+.5+k*.48,h+1.12+k*.48,z-.28,z+.28)
        yield 'gold',block(-.27,.27,h+3.75,h+4.1,z-1,z+1)
    yield 'comb',block(-.22,.22,h+.18,h+.65,-length,length)


def nave(n,h):
    length = 4*n
    for j in range(-26,26):
        for z in range(-length,length,4):
            yield "board",block(j*.5,j*.5+.498,.45,.8,z,z+4)
    for i in range(-n,n):
        z = i*4+2
        for s in (-1,1):
            for x,t in [(6.6,h-7),(11.5,9.14)]:
                x *= s
                yield 'ishi',block(x-.74,x+.74,0,.45,z-.74,z+.74)
                yield 'mast',block(x-.43,x+.43,.8,t,z-.43,z+.43)
                yield 'knee',brace(x,t-4,z,-s*2.7,4 if abs(x)<8 else 6.7)
            for j in range(12):
                a = z-2+j/3
                yield 'stave',block(s*12-.12,s*12+.12,.8,8.5 if j%4 else 6,a,a+.32)
            yield 'bench',block(3.5*s-2.5,3.5*s+2.5,1.23,1.37,z-.22,z+.22)
            for x in (2,5):
                yield 'foot',block(x*s-.16,x*s+.16,.8,1.23,z-.2,z+.2)
        yield 'tie',block(-7.1,7.1,h-7,h-6.6,z-.22,z+.22)
        yield 'king',block(-.23,.23,h-6.6,h-.59,z-.23,z+.23)
        if i%2==0:
            z += 2
            for role,m in rotor():
                yield role,m.apply_translation([0,11,z])
            for s in (-1,1):
                yield 'socket',bearing().apply_translation([s*6.6,11,z])
                yield 'standard',block(s*6.6-.5,s*6.6+.5,.8,10.2,z-.8,z+.8)
    for s in (-1,1):
        for j in range(-32,33):
            x = j*.4
            t = h if abs(x)<7.6 else 21
            yield 'face',block(x-.19,x+.19,5 if abs(j)<6 else .8,t-abs(x),s*length-.14,s*length+.14)
        for j in range(12):
            yield 'gold',brace(0,h-7,s*(length+.2),(-1)**j*(2+j*.33),5-j*.4)
        for j in range(-length,length):
            yield "mullion",block(s*7.4-.2,s*7.4+.2,13.4,h-7.4,j-.1,j)
            yield 'light',block(s*7.4-.1,s*7.4+.1,14,h-7.4,j,j+.9)
    yield from canopy(8,h,length+2)
    for s in (-1,1):
        for role,m in canopy(7,14,length+1):
            if s*m.bounds.mean(0)[0]>0:
                yield role,m.apply_translation([s*7,0,0])


def members():
    for s in (0,-1,1):
        for role,m in nave(12,34) if not s else nave(8,26):
            yield role,m.apply_translation([32*s,0,0])
