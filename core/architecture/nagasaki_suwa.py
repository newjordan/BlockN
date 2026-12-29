"""Suwa festival colonnade. Hypothetical pole-operated giant dragon, Y up, metres."""
from math import pi, cos
import numpy as np
import trimesh
from .akita import rod
from .garan import place
from .kigumi import block, tokyo
from .nagahama import roof
from .nagasaki_jaodori import eye
from .nagasaki_kunchi import turn
from .woolhall import cut_stock


COUNT = 16


def hinge(yaw):
    """Incoming fork and pinned tongue. Lower squared end takes a transverse key."""
    rot = turn(-pi/2,0) if yaw else np.eye(4)
    def stock():
        for s in (-1,1):
            yield 'fork',eye(-1,0,.32*s-.1,.32*s+.1)
        yield 'tongue',eye(1,0,-.21,.21)
        yield 'pin',trimesh.creation.cylinder(.15,.84,sections=32)
        yield 'cap',trimesh.creation.cylinder(.23,.09,sections=32).apply_translation([0,0,.465])
        yield 'tail',cut_stock([-.1,.1],[-.1,-.04,.04,.1],[-.7,-.53,-.43,-.42],
                              lambda i,j,k:(j,k)!=(1,1))
        yield 'key',block(-.29,.29,-.04,.04,-.53,-.43)
    for role,m in stock():
        yield role,m.apply_transform(rot)


def scales():
    for j in range(6):
        x = 3.1+j*.36
        for k in range(24):
            a = (k+.5*(j%2))*pi/12
            r = 1.25-.13*abs(j-2.5)
            m = block(x,x+.36,r,r+.09,-.129*r,.129*r)
            yield ('gold','jade','sea','jade')[(k+j)%4],m.apply_transform(turn(a,0))
        for k in range(4):
            a = k*pi/2
            yield 'rib',block(x+.11,x+.23,.18,r,-.05,.05).apply_transform(turn(a,0))
    yield 'pole',rod((4,-.19,0),(4,-3.45,0),.078)
    for j in range(4):
        yield 'flame',rod((3.45+j*.36,1,0),(3+j*.36,1.9,0),.145)


def mask():
    yield 'jade',block(3,5.2,-1,1.35,-1.2,1.2)
    for s in (-1,1):
        yield 'flame',block(5.2,6.8,s*.65-.21,s*.65+.21,-.91,.91)
        for j in range(7):
            for z in (-.75,.75):
                yield 'ivory',rod((5.34+j*.21,s*.44,z),(5.34+j*.21,s*.17,z),.081)
        for role,r,d in [('gold',.5,1.2),('ink',.28,1.35)]:
            yield role,rod((4.75,.67,s*d),(4.75,.67,s*(d+.15)),r)
        yield 'gold',rod((4,1,s*.73),(2.54,2.73,s*1.52),.17)
        yield 'gold',rod((6,.7,s*.8),(4,-.3,s*3),.06)
    yield 'pole',rod((4,-1,0),(4,-3.45,0),.08)


def dance(count=COUNT):
    """Return rest geometry tagged by parent hinge (-1 = fixed)."""
    for i in range(count):
        x = 6*i-48
        for axis in range(2):
            n = i*2+axis
            for role,m in hinge(axis==0):
                yield n-(role!='tongue'),role,m.apply_translation([x+axis*2,5,0])
        yield 2*i,'cross',block(x+.85,x+1.15,4.58,5.42,-.42,.42)
        yield 2*i+1,'spine',block(x+2.85,x+5.15,4.79,5.21,-.21,.21)
        for role,m in (mask() if i==count-1 else scales()):
            yield 2*i+1,role,m.apply_translation([x,5,0])


def pavilion():
    yield 'ishi',block(-56,56,-.6,0,-22,22)
    yield 'red',block(-50,-48.85,0,5.42,-.42,.42)
    for i in range(-104,104):
        yield 'board',block(i/2,i/2+.5,0,.28,-8,8)
    for s in (-1,1):
        for j in range(9):
            y,z = .55*j,s*(9+j)
            yield 'sill',block(-52,52,0,y+.4,z-.5,z+.5)
            for i in range(-51,51):
                yield 'mat' if (i+j)%5 else 'jade',block(i,i+.97,y+.4,y+.49,z-.46,z+.46)
    for center,h,w,length in [(-38,15,16,20),(0,22,25,22),(38,15,16,20)]:
        yield from place(roof(w,length,h,7,44,60),center,0)
        for s in (-1,1):
            x = center+s*(w-4)
            for j in range(-4,5):
                z = j*4.5
                if abs(z)<8:
                    continue
                yield 'red',block(x-.43,x+.43,0,h-1.1,z-.43,z+.43)
                for role,m in place(tokyo(0,h-1.1,0,-s),x,z,1,1):
                    yield role,m
                yield 'gold',block(x-.63,x+.63,h-.46,h,z-.63,z+.63)
            yield 'plate',block(x-.23,x+.23,h,h+.42,-length,length)
        for z in np.linspace(1-length,length-1,9):
            yield 'tie',block(center-w+3.8,center+w-3.8,h+.42,h+.84,z-.16,z+.16)
            for j in range(3-w,w-2):
                top = h+7*(1-abs(j)/w)**1.55+.6*(z/length)**8-.28
                if top>h+.84:
                    yield 'strut',block(center+j-.1,center+j+.1,h+.84,top,z-.1,z+.1)
            for j in range(4-w,w-3):
                y = h-1.5-.8*cos(j*pi/8)
                yield 'cord',rod((center+j,h+.42,z),(center+j,y,z),.035)
                yield 'lamp',rod((center+j,y,z),(center+j,y-1,z),.34)


def members():
    yield from pavilion()
    for _,role,m in dance():
        yield role,m
