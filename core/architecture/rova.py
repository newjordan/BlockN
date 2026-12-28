"""Rova-inspired highland palace study. Four veranda fronts around a mast hall."""
import numpy as np
from trimesh.transformations import rotation_matrix
from .bonsho import rod
from .garan import slope
from .hida import timber
from .kigumi import block
from .woolhall import cut_stock


def carrier():
    # Exterior is +Z. The key's flat face bears on the room side of
    # the post; the oblique rear face draws the shoulders up tight.
    yield 'jamb',cut_stock([-.4,-.15,.15,.4],[0,5.36,5.76,6],[-.4,.4],
                           lambda i,j,k:(i,j)!=(1,1))
    beam = cut_stock([-.26,-.15,-.08,.08,.15,.26],[5.2,5.36,5.76,6],
                     [-.91,-.58,-.4,.4,4.4],lambda i,j,k:
                     k==3 or j==1 and 1<=i<=3 and (i,k)!=(2,1))
    key = block(-.08,.08,5.04,5.98,-.58,-.4)
    for m in (beam,key):
        v = m.vertices
        mask = v[:,2]==-.58
        v[mask,2] -= (v[mask,1]-5.36)*.18
    yield 'carrier',beam
    yield 'tusk',key


def front(w):
    for x in range(-w,w+1,4):
        for z in (0,4):
            yield 'pad',block(x-.57,x+.57,0,.8,z-.57,z+.57)
        for n in range(3):
            y = .8+6*n
            for role,m in carrier():
                yield role,m.apply_translation([x,y,0])
            yield 'column',block(x-.22,x+.22,y,y+5.2,3.78,4.22)
            for s in (-1,1):
                yield 'brace',timber([x,y+3.48,4],[x+s*1.58,y+5.3,4],.12)
            if x==w:
                continue
            for i in range(16):
                a = x+.4+.2*i
                if 4<=i<12:
                    if abs(x+2)>2:
                        yield 'wall',block(a,a+.198,y,y+1.3,-.13,.13)
                        yield 'screen',block(a,a+.07,y+1.3,y+4.1,-.06,.06)
                else:
                    yield 'wall',block(a,a+.198,y,y+4.1,-.13,.13)
                yield 'wall',block(a,a+.198,y+4.1,y+6,-.13,.13)
                if n and 0<i<15:
                    for h,r in [(0,.04),(.35,.083),(.56,.05),(.95,.078),(1.12,.04)]:
                        yield 'spindle',block(a-.4-r,a-.4+r,y+h,y+h+.35,4-r,4+r)
            if n:
                yield 'rail',block(x,x+4,y+1.45,y+1.61,3.89,4.11)
            for i in range(8):
                a = x+i*.5
                yield 'diamond',timber([a,y+4.42,4],[a+.25,y+5.2,4],.055)
                yield 'diamond',timber([a+.25,y+5.2,4],[a+.5,y+4.42,4],.055)
            yield 'frieze',block(x,x+4,y+4.32,y+4.45,3.91,4.09)


def members():
    yield 'ishi',block(-18.6,18.6,0,.8,-14.6,14.6)
    for i in range(4):
        mat = rotation_matrix(i*np.pi/2,[0,1,0])
        mat[:3,3] = mat[:3,2]*(14 if i%2 else 10)
        for role,m in front(8 if i%2 else 16):
            yield role,m.apply_transform(mat)
    mast = rod([0,.8,0],[0,37,0],1.18)
    yield 'mast',mast
    yield 'crown',rod([0,37,0],[0,39,0],.31)
    for y in (6.8,12.8):
        for x in range(-12,13,4):
            for s in (-1,1):
                yield 'inner',block(x-.28,x+.28,y-6,y-.6,s*6-.28,s*6+.28)
                yield 'joist',block(x-.19,x+.19,y-.6,y,min(s*2.4,s*9.6),max(s*2.4,s*9.6))
        for s in (-1,1):
            yield 'header',block(-14,14,y-.54,y,s*2.4-.15,s*2.4+.15)
        for i in range(90):
            x = -18+.4*i
            for a,b in ([(-14,-2.4),(2.4,14)] if -2.41<x<2.39 else [(-14,14)]):
                yield 'board',block(x,x+.398,y,y+.14,a,b)
        for j in range(36):
            h = y-6+.14+j/6
            mat = rotation_matrix(j*np.pi/18,[0,1,0])
            step = block(1.15,2.39,h-.13,h,-.21,.21)
            step.vertices[:,2] *= step.vertices[:,0]/2.39
            yield 'tread',step.apply_transform(mat)
            yield 'newel',block(2.29,2.36,h,h+1,-.04,.04).apply_transform(mat)
    yield 'ridge',block(-20,20,39,39.6,-.37,.37)
    for s in (-1,1):
        for i in range(80):
            x = -20+i*.5
            for j in range(80):
                a,b = sorted([s*j*.2,s*(j+1)*.2])
                yield slope('slate' if (j+3*i)%7 else 'shingle',x,x+.497,a,b,
                            lambda x,z:39.3-1.4*abs(z),.21)
        for x in range(-18,19,2):
            yield 'rafter',timber([x,16.6,s*16],[x,39,0],.19)
            if x%4==0:
                yield 'strut',timber([x,18.8,s*10],[x,30,s*6],.22)
        for j in range(50):
            z = j*.2
            yield 'gablewood',block(s*14-.13,s*14+.13,18.8,39-1.4*(z+.2),
                                    min(s*z,s*(z+.198)),max(s*z,s*(z+.198)))
            yield 'gablewood',block(s*14-.13,s*14+.13,18.8,39-1.4*(z+.2),
                                    min(-s*z,-s*(z+.198)),max(-s*z,-s*(z+.198)))
        for t in (-1,1):
            yield 'horn',timber([s*19.8,16.6,16*t],[s*19.8,44.04,-3.6*t],.24)
        for j in range(6):
            yield 'approach',block(-4,4,0,.8-j*.13,14.825*s+j*.45*s-.225,14.825*s+j*.45*s+.225)
        for x in range(-16,17,4):
            yield 'wallplate',block(x-2,x+2,18.8,19.22,14*s-.3,14*s+.3)
