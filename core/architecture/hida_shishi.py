"""Hida Shishi — imagined mountainside lion dance tribune. Metres, Y up."""
import numpy as np
import trimesh
from .garan import place
from .nagahama import SIGNS, roof
from .naruto_ningyo import gallery
from .woolhall import block, cut_stock

BAYS = range(-36,37,12)
LENGTH = 3.2
RADIUS = 2.4


def toggle(p=.85):
    """Local slider-to-jaw axis. Blind sockets with transverse tusks at both ends."""
    y = [-.34,-.18,-.07,.07,.18,.34]
    z = [-.25,-.11,.11,.25]
    xs = []
    for a,b,c,d in ((.34,.55,p,1.17),(2.86,2.65,LENGTH-p,2.03)):
        grid = sorted([a,b,c-.07,c+.07,d])
        yield 'socket',cut_stock(grid,y,z,lambda i,j,k: not (
            k==1 and 1<=j<=3 and i!=(0 if a<b else 3) or j==2 and i==(2 if a<b else 1)))
        xs.extend(sorted([b,c-.07,c+.07,d]))
    yield 'link',cut_stock(xs,y[1:-1],z[1:3],lambda i,j,k:not(j==1 and i in (1,5)))
    for c in (p,LENGTH-p):
        yield 'tusk',block(c-.07,c+.07,-.07,.07,-.34,.34)


def drum(x,y,z,r,w,bore=0):
    m = (trimesh.creation.annulus(bore,r,w,sections=40) if bore else
         trimesh.creation.cylinder(r,w,sections=40))
    return m.apply_translation([x,y,z])


def action():
    yield 'jaw',block(-.43,4.45,5.68,6.27,-1.84,1.84)
    yield 'lip',block(.45,4.53,6.27,6.41,-1.92,1.92)
    for i in range(-4,5):
        yield 'ivory',block(4.12,4.48,6.41,6.79,i*.39-.17,i*.39+.17)
    for s in SIGNS:
        yield 'axle',drum(RADIUS,6,s*2.23,.145,.78)
        yield 'axle',drum(0,6,s*2.28,.21,.88)
    low = 6-np.sqrt(LENGTH**2-RADIUS**2)
    yield 'slider',block(-.24,.24,low-1.8,low+.24,-1.89,1.89)
    yield 'rod',drum(0,low,0,.145,5.24)
    for s in SIGNS:
        frame = trimesh.transformations.rotation_matrix(np.arccos(RADIUS/LENGTH),[0,0,1])
        frame[:3,3] = [0,low,s*2.24]
        for role,m in toggle():
            yield role,m.apply_transform(frame)
        for x in (0,LENGTH):
            eye = drum(x,0,0,.38,.48,.155)
            eye.vertices[:,0] = np.clip(eye.vertices[:,0],x-.34,x+.34)
            yield "eye",eye.apply_transform(frame)


def lion():
    for s in SIGNS:
        z = s*2.23
        yield 'bearing',drum(0,6,z,.43,.58,.22)
        yield 'post',block(-1.36,-.82,1,5.57,z-.25,z+.25)
        yield 'arm',block(-1.36,.32,5.57,5.77,z-.25,z+.25)
        yield 'post',block(-.32,.32,6.43,7.26,z-.25,z+.25)
        yield 'post',block(-2.1,-1.4,1,7.26,z-.25,z+.25)
        yield 'ear',drum(-1,9.6,s*2.42,1.15,.45)
        yield 'gold',drum(-1,9.6,s*2.67,.78,.05)
        for x,r,role in ((2.94,.86,'gold'),(3.43,.52,'ink'),(3.8,.19,'ivory')):
            yield role,trimesh.creation.icosphere(2,r).apply_translation([x,9.13,s*1.37])
        yield 'ink',block(4.49,4.68,8,8.49,s*.61-.35,s*.61+.35)
        for i in range(14):
            yield 'mane',drum(-2.2+.14*i,7.8+.21*i,s*2.53,.45,.36)
    yield 'mask',block(-2.6,3,7.26,10.2,-2.53,2.53)
    yield 'lip',block(3,4.51,7.26,8,-2,2)
    yield 'ink',block(3,4.5,8,8.65,-1.3,1.3)
    for i in range(-4,5):
        yield 'ivory',block(4.12,4.48,6.87,7.26,i*.39-.17,i*.39+.17)
    yield 'guide',cut_stock([-.5,-.26,.26,.5],[2.28,2.48],[-2,-1.91,1.91,2],
                           lambda i,j,k:i!=1 or k!=1)


def pavilion(h):
    for s in SIGNS:
        x = s*5.1
        for t in SIGNS:
            z = 5.36*t
            yield 'red',block(x-.26,x+.26,1,h-1,z-.26,z+.26)
            for j in range(4):
                w = .33+.17*j
                yield 'gold' if j%2 else 'red',block(x-w,x+w,h-2+.25*j,h-1.75+.25*j,z-.34,z+.34)
        yield 'tie',block(x-.28,x+.28,h-1,h-.54,-6,6)
        yield 'lintel',block(-6.24,6.24,h-.54,h-.28,5.36*s-.22,5.36*s+.22)
        for i in range(-10,11):
            z = .48*i
            for j in range(int(h)-11):
                y = h-1-.65*j
                yield 'amber' if (j+abs(i))%4 else 'red',block(x-.19,x+.19,y-.55,y,z-.2,z+.2)
                yield 'ink',block(x-.15,x+.15,y-.65,y-.55,z-.16,z+.16)
    yield from roof(6.45,6,h,3.8,22,36)
    for j in range(48):
        yield 'board',block(-6,6,.71,1,-6+j*.25,-5.75+j*.25)
    yield 'ishi',block(-6,6,-3,.71,-6,6)
    yield from lion()


def members():
    for j in range(-8,9):
        yield from place(gallery(),32,5.1*j,3)
    for z in BAYS:
        yield from place(pavilion(18-abs(z)/6),0,z)
    for z in BAYS:
        yield from place(action(),0,z)
