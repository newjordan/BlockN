"""Yumi — conjectural Nagoya pageant of overscale automata. Metres, Y up."""
import numpy as np
import trimesh
from .garan import place
from .nagahama import SIGNS, roof
from .naruto_ningyo import gallery
from .echigo_toro import seats
from .woolhall import block, cut_stock

BAYS = range(-48,49,12)


def follower(p=.21):
    """Twin fore-and-aft pins lock the sliding tongue into a deep flat tappet."""
    xs = [-2.51,-2.27,-2.13,-1.89]
    ys = [5.62,6-p-.06,6-p+.06,6+p-.06,6+p+.06,6.38]
    zs = [-1.32,-1.16,-.84,-.68]
    yield 'shoe',cut_stock(xs,[5.35]+ys+[6.65],zs,lambda i,j,k:
        not (0<j<6 and (k==1 or i==1 and j in (2,4))))
    yield 'tongue',cut_stock([-4.7]+xs,ys,zs[1:3],lambda i,j,k:
        not (i==2 and j in (1,3)))
    for s in SIGNS:
        yield 'peg',block(-2.27,-2.13,6+p*s-.06,6+p*s+.06,-1.43,-.57)


def action():
    yield 'cam',trimesh.creation.cylinder(.78,.45,sections=96).apply_translation([-1.11,6,-1])
    yield 'shaft',trimesh.creation.cylinder(.19,3,sections=32).apply_translation([-.75,6,.725])
    yield from follower()
    yield 'lift',block(-2.38,-2.02,6.65,7.85,-1.15,-.85)
    yield 'hand',block(-2.45,-2,7.85,8.15,-1.2,-.8)
    yield 'arrow',block(-2,3.55,7.96,8.04,-1.04,-.96)
    for s in SIGNS:
        m = block(-2,2.3,7.98,8.02,-1.08,-1.04)
        m.vertices[:,1] += s*2.72*(m.vertices[:,0]+2)/4.3
        yield 'string',m


def float_house(robe):
    for s in SIGNS:
        x = s*3.3
        yield 'axle',block(x-.2,x+.2,1.1,1.5,-3.65,3.65)
        yield 'runner',block(-5,5,1.5,2.6,s*2.3-.25,s*2.3+.25)
        for t in SIGNS:
            z = 3.35*t
            yield 'rim',trimesh.creation.annulus(1.08,1.3,.48,sections=48).apply_translation([x,1.3,z])
            for j in range(8):
                a = np.pi*j/8
                yield 'gold',block(-1.08,1.08,-.05,.05,-.18,.18).apply_transform(
                    trimesh.transformations.rotation_matrix(a,[0,0,1])).apply_translation([x,1.3,z])
            u = 4.9*s
            yield 'red',block(u-.18,u+.18,2.9,11.6,z-.18,z+.18)
            for j in range(4):
                w = .34+.14*j
                yield 'gold' if j%2 else 'red',block(u-w,u+w,10.4+.3*j,10.7+.3*j,z-.27,z+.27)
        yield 'lintel',block(-5.65,5.65,11.6,12,3.35*s-.2,3.35*s+.2)
        for i in range(-11,12):
            u = i*.42
            yield 'amber',block(u-.17,u+.17,9.65,10.35,3.35*s-.17,3.35*s+.17)
            yield 'cord',block(u-.03,u+.03,10.35,11.6,3.35*s-.03,3.35*s+.03)
            yield 'gold',block(u-.05,u+.05,2.9,3.92,s*3.55-.05,s*3.55+.05)
        yield 'red',block(-5,5,3.92,4.06,s*3.55-.08,s*3.55+.08)
        for r,m in seats(s*3.35,0,4.6,12.28,2.8,18,12):
            m.vertices[:,2] *= .96
            m.vertices[:,1] += (m.vertices[:,1]>12)*.6*((m.vertices[:,2]/5.8)**8-(m.vertices[:,2]/5.76)**8)
            yield from place([(r,m)],0,0,1)
    yield from place(roof(4.6,5.8,12.28,2.8,18,28),0,0,1)
    for j in range(30):
        yield 'board',block(-5.25,5.25,2.6,2.9,-3.75+.25*j,-3.5+.25*j)
    for i in range(-24,25):
        x = i*.19
        yield 'renji',block(x-.035,x+.035,2.9,11.6,3.3,3.45)
        for j in range(12):
            y = 2.9+.72*j
            yield 'gold' if j==abs(i)//3 else robe,block(x+.035,x+.155,y,y+.71,3.35,3.4)
    yield 'guide',cut_stock([-3.85,-3.17],[5.39,5.61,6.39,6.61],[-1.4,-1.17,-.83,-.6],
                            lambda i,j,k:not(j==k==1))
    yield 'post',block(-3.85,-3.17,2.9,5.39,-1.4,-.6)
    for z in (-.4,1.85):
        yield 'bearing',trimesh.creation.annulus(.2,.41,.65,sections=32).apply_translation([-.75,6,z])
        yield 'post',block(-1.09,-.41,2.9,5.59,z-.32,z+.32)
    yield robe,block(-1.5,.36,2.9,8.21,.02,1.42)
    yield 'gold',block(-1.56,.42,6.64,7,-.04,1.48)
    yield 'mask',trimesh.creation.icosphere(2,.77).apply_translation([-.55,8.92,.69])
    yield 'ink',block(-1.28,.18,9.36,9.86,.02,1.4)
    yield 'ink',block(-.87,-.23,9.86,10.45,.4,1.04)
    for x in (-.7,-.17):
        yield 'ink',block(x-.09,x+.09,8.97,9.06,-.08,.11)
    yield robe,block(.36,2.48,7.25,7.76,-.42,.85)
    yield 'mask',block(2.2,2.55,7.35,7.69,-1,-.42)
    yield robe,block(-2,-1.25,7.4,8.2,-.8,.02)
    for i in range(-16,16):
        m = block(2.24,2.36,8+.17*i,8+.17*(i+1),-1.11,-1.04)
        m.vertices[:,0] += .58*(1-((m.vertices[:,1]-8)/2.72)**2)
        yield 'gold',m
    yield 'grip',block(2.55,2.84,7.4,7.63,-1.11,-.89)


def members():
    yield 'ishi',block(-56,56,-3.1,0,-10,10)
    for s in SIGNS:
        for j in range(-10,11):
            yield from place(gallery(),5.1*j,28 if s<0 else -28,0 if s<0 else 2)
    for i,x in enumerate(BAYS):
        yield from place(float_house(('jade','red','indigo')[i%3]),x,0)
    for x in BAYS:
        yield from place(action(),x,0)
