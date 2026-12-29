"""Imagined Uji tea terraces. Parallel cranks lift a common perforated draw rail."""
import numpy as np
import trimesh
from .kigumi import block, mitesaki, sori
from .zaan_wind import pierced, turn


PITCH = .6
THROW = .42


def journal(a,b,r):
    return turn(trimesh.creation.cylinder(r,height=b-a,sections=48),np.pi/2).apply_translation([(a+b)/2,0,0])


def socket(a,b,width,depth,bore):
    m = pierced(1,0,bore,a,b,True)
    m.vertices[:96,:2] *= [depth,width]
    return turn(m,np.pi/2)


def row():
    # Axle driven through the blade and two bearings. Crank outboard of right jamb.
    yield 'vane',socket(-2.29,1.89,.082,.26,.05)
    yield 'axle',journal(-2.54,2.26,.05)
    yield 'web',block(2.14,2.26,-.065,.065,-THROW+.07,-.08)
    yield 'boss',socket(2.14,2.26,.08,.08,.05)
    yield 'eye',socket(2.14,2.26,.07,.07,.035).apply_translation([0,0,-THROW])
    yield 'pin',journal(2.14,2.52,.035).apply_translation([0,0,-THROW])
    yield 'left',socket(-2.52,-2.32,.3,.16,.054)
    yield 'right',socket(1.92,2.12,.3,.16,.054)
    yield 'draw',socket(2.29,2.47,.3,.1,.039).apply_translation([0,0,-THROW])


def loft(levels):
    h = levels*6
    for z in (-9,-3,3,9):
        for x in range(-12,13,6):
            yield 'ishi',block(x-.45,x+.45,0,.6,z-.45,z+.45)
            for foot in range(0,h,6):
                yield 'post',block(x-.24,x+.24,foot or .6,foot+6,z-.24,z+.24)
            if abs(z)==9:
                yield from mitesaki(x,h,z,z//9)
            for y in range(0,h,6):
                if z<9:
                    yield 'beam',block(x-.2,x+.2,y+.62,y+1,z+.24,z+5.76)
                if x<12:
                    yield 'tie',block(x+.24,x+5.76,y+.62,y+1,z-.2,z+.2)
                    if z<9:
                        for j in range(15):
                            a = x+j*.4
                            yield 'board',block(a,a+.398,y+1,y+1.16,z,z+6)
    for y in range(0,h,6):
        for x in range(-9,10,6):
            yield 'sill',block(x-2.76,x+2.2,y+1.16,y+1.5,-9.2,-8.8)
            yield 'lintel',block(x-2.76,x+2.2,y+5.7,y+6,-9.2,-8.8)
            for j in range(7):
                for role,m in row():
                    yield role,m.apply_translation([x,y+1.8+j*PITCH,-9])
            for j in range(15):
                a = x-2.7+j*.36
                yield 'renji',block(a,a+.09,y+1.16,y+6,8.92,9.08)
            # Stacked bamboo drying trays on four legs either side of central aisle.
            for z in (-5,5):
                for u in (-2.08,2.08):
                    for v in (-1,1):
                        yield 'leg',block(x+u-.08,x+u+.08,y+1.16,y+4.6,z+v-.08,z+v+.08)
                for j in range(6):
                    t = y+1.6+j*.55
                    yield 'tray',block(x-2,x+2,t,t+.07,z-.92,z+.92)
                    for s in (-1,1):
                        yield 'lip',block(x-2,x+2,t-.1,t,z+s*.99-.07,z+s*.99+.07)
                    yield 'tea',block(x-1.95,x+1.95,t+.07,t+.14,z-.88,z+.88)
    for s in (-1,1):
        yield 'plate',block(-13,13,h+1.8,h+2.1,10.8*s-.2,10.8*s+.2)
        yield 'beam',block(-12.3,12.3,h,h+.42,3*s-.2,3*s+.2)
    for x in (-3,0,3):
        yield 'tie',block(x-.22,x+.22,h+.42,h+.84,-3.3,3.3)
        yield 'king',block(x-.18,x+.18,h+.84,h+9.2,-.1,.1)
    yield from sori(14,11,10.9,7,h+2.2,9)
    yield 'ridge',block(-3.6,3.6,h+9.2,h+9.94,-.22,.22)


def members():
    for i in range(-3,4):
        x,z = 30*i,7*abs(i)
        base = 6-2*abs(i)
        for j in range(base+1):
            for a in range(-15,15,3):
                yield 'terrace',block(x+a,x+a+3,j-1,j,z-12,z+12)
        for role,m in loft(5-abs(i)):
            yield role,m.apply_translation([x,base,z])
