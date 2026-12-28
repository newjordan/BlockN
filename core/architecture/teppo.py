"""Teppō-zēki inspired Kiso log drive. Five gated chutes; upstream +X, Y up."""
import numpy as np
import trimesh
from .garan import slope
from .kigumi import block


def bored(left, right, bottom, top, half):
    # Map quarter arcs onto successive edges so even asymmetric blanks retain corners.
    m = trimesh.creation.annulus(r_min=.142, r_max=1, height=2*half, sections=32)
    xy = m.vertices[:,:2]
    outer = np.linalg.norm(xy,axis=1)>.5
    t = (np.arctan2(xy[outer,1],xy[outer,0])*2/np.pi+.5)%4
    corners = np.array([[right,bottom],[right,top],[left,top],[left,bottom],[right,bottom]])
    xy[outer] = np.column_stack([np.interp(t,range(5),axis) for axis in corners.T])
    return m


def rocker(angle):
    for s in (-1,1):
        yield 'fork',bored(-.39,.39,-1,.42,.15).apply_translation([0,0,s*.36])
    arm = bored(-6,2.3,-.28,.28,.2)
    yield 'lever',arm.apply_transform(trimesh.transformations.rotation_matrix(angle,[0,0,1]))
    yield 'pin',trimesh.creation.cylinder(radius=.14,height=1.22,sections=32)


def gate(angle):
    # Fixed length lanyard: the tip traces a circle while the stoplogs slide vertically.
    dx = 2*np.cos(angle)-2
    tip = 6+2*np.sin(angle)
    lift = tip-np.sqrt(9-dx*dx)-3
    for i in range(10):
        yield 'stoplog',block(-.18,.18,lift+.3*i,lift+.3*(i+1),-4.25,4.25)
    yield 'bolster',block(-2.4,-1.6,4.5,5,-4.8,4.8)
    for s in (-1,1):
        z = 2.5*s
        for role,m in rocker(angle):
            yield role,m.apply_translation([-2,6,z])
        for x in (-.24,.24):
            yield 'strap',block(x-.06,x+.06,lift,3+lift,z-.1,z+.1)
        yield 'rope',trimesh.creation.cylinder(radius=.063,sections=12,
            segment=[[0,3+lift,z],[dx,tip,z]])
        for x in (-.46,.46):
            yield 'guide',block(x-.27,x+.27,0,5,*sorted((s*3.8,s*4.6)))


def bed(x):
    return np.sign(x)*np.maximum(abs(x)-3,0)*.25


def chute():
    for i in range(-30,30):
        a = .3*i
        for j in range(-4,4):
            yield slope('lining',a,a+.3,j,j+1,lambda x,z: bed(x)-.19,.19)
        for s in (-1,1):
            for j in range(12):
                if abs(a+.15)<.75:
                    continue
                yield slope('crib',a,a+.3,*sorted((4*s,4.4*s)),lambda x,z: bed(x)+.25*j,.25)
            yield slope('walk',a,a+.3,*sorted((4.4*s,7.4*s)),lambda x,z: bed(x)+2.8,.2)
    for i in range(-9,9):
        yield slope('sleeper',i,i+1,-7.4,7.4,lambda x,z: bed(x)-.69,.5)
        for s in (-1,1):
            z = 7.15*s
            yield 'baluster',block(i-.07,i+.07,bed(i)+3,bed(i)+4,z-.07,z+.07)
            yield slope('rail',i,i+1,z-.09,z+.09,lambda x,z: bed(x)+4,.14)
            for d in (4.55,6.8):
                yield slope('prop',i,i+.28,s*d-.14,s*d+.14,lambda x,z: bed(x)-.19,2.99)


def shed():
    for x in (-8,-5,-2,1,4):
        for s in (-1,1):
            z = s*4.45
            yield 'mast',block(x-.3,x+.3,bed(x)-.69,4.5 if x==-2 else 8.6,z-.3,z+.3)
            if x==-2:
                yield 'mast',block(x-.3,x+.3,5,8.6,z-.3,z+.3)
        yield 'tie',block(x-.22,x+.22,8.6,9,-6,6)
        for z in range(-6,7,2):
            yield 'strut',block(x-.14,x+.14,9,12-.45*abs(z),z-.15,z+.15)
    for z in range(-6,7,2):
        yield 'purlin',block(-9,5,12-.45*abs(z),12.24-.45*abs(z),z-.12,z+.12)
    def roof(x,z):
        return 12.42-.45*abs(z)+.17*np.maximum(abs(x+2)-6,0)**2
    for j in range(56):
        x = -9+.25*j
        for s in (-1,1):
            yield slope('rafter',x+.06,x+.19,*sorted((0,8*s)),lambda x,z: roof(x,z)-.18,.18)
            for k in range(20):
                yield slope('kawara',x,x+.25,*sorted((.4*k*s,.4*(k+1)*s)),roof,.11)
        yield slope('ridge',x,x+.25,-.21,.21,lambda x,z: roof(x,z)+.11,.38)


def members():
    for i in range(-2,3):
        offset = [18*i,3*i,0]
        for stock in (chute(),gate(.15*(i+2)),shed()):
            for role,m in stock:
                yield role,m.apply_translation(offset)
        for j in range(-9,9,3):
            for z in (-6,-2,2,6):
                pad = block(j,j+3,-11,0,z-2,z+2)
                top = pad.vertices[:,1]==0
                pad.vertices[top,1] = 3*i+bed(pad.vertices[top,0])-.69
                yield 'ishi',pad.apply_translation([18*i,0,0])
        for j in range(-3,4):
            yield 'hinoki',trimesh.creation.cylinder(radius=.24,sections=14,
                segment=[[18*i+3,3*i+.26,j],[18*i+8,3*i+1.51,j]])
