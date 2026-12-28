"""Edo festival review. Three indexed karakuri stages, metres Y up."""
import numpy as np
import trimesh
from .daibutsuden import tier
from .garan import place
from .hakama_shoro import rod
from .kigumi import block, solid, sori, _U, _V, _W


def wheel():
    # Square axle flat to circular boss, twelve paired spokes and iron tyre.
    for j in range(48):
        a = (j+_W)*np.pi/24
        c,s = np.cos(a),np.sin(a)
        bore = .22/np.maximum(abs(c),abs(s))
        for role,r,t,w in [('hub',bore,.56,.36),('spoke',.56,1.66,.11),
                           ('felloe',1.66,1.94,.23),('iron',1.94,2,.24)]:
            if role=='spoke' and j%4>=2:
                continue
            d = r+(t-r)*_V
            yield role,solid(np.column_stack((4+w*(2*_U-1),2+d*c,d*s)))
    for z in (-.22,.08):
        yield 'prong',block(4.36,4.54,1.78,2.22,z,z+.14)
    yield 'end',block(4.54,4.8,1.78,2.22,-.22,.22)
    yield 'peg',block(4.36,4.54,1.25,2.22,-.08,.08)
    yield 'head',block(4.3,4.6,2.22,2.45,-.16,.16)


def guide(level):
    # Slide a perforated stile inside a boxed guide; selected hole rests on a dog.
    for x in (-.42,.24):
        yield 'guide',block(x,x+.18,3,10,-.42,.42)
    for z in (-.42,.24):
        yield 'guide',block(-.24,.24,3,10,z,z+.18)
    y = 4+level
    for z in (-.22,.08):
        yield 'stile',block(-.22,.22,y,y+6.75,z,z+.14)
    for lo,hi in [(0,3),(3.2,4),(4.2,5),(5.2,6),(6.2,6.75)]:
        yield 'web',block(-.22,.22,y+lo,y+hi,-.08,.08)
    yield 'dog',block(-.64,.64,10,10.2,-.08,.08)


def puppet(color):
    for s in (-1,1):
        yield 'boot',block(s*.42-.2,s*.42+.2,0,1,-.4,.3)
        yield color,rod([s*.55,2,0],[s*1.5,2.7,-.4],.32)
        yield 'gold',rod([s*1.5,2.7,-.4],[s*1.5,3.5,-.4],.08)
    robe = block(-1,1,.6,2.3,-.48,.48)
    robe.vertices[:,0] *= 1.18-.26*robe.vertices[:,1]
    yield color,robe
    yield 'gold',block(-.86,.86,1.35,1.56,-.5,.5)
    yield 'mask',trimesh.creation.icosphere(radius=.58).apply_translation([0,2.8,0])
    yield 'iron',rod([0,3.2,0],[0,3.5,0],.7)
    yield 'gold',rod([0,3.5,0],[0,4,0],.25)


def cart(level,color):
    if level not in range(4):
        raise ValueError('no locking hole')
    for z in (-3,3):
        yield 'axle',block(-4.36,4.36,1.78,2.22,z-.22,z+.22)
        for turn in (0,2):
            yield from place(wheel(),0,z,turn)
    for x in (-2,0,2):
        yield 'runner',block(x-.25,x+.25,2.22,2.8,-6,6)
    y = 11+level
    for i in range(40):
        z = i/4-5
        yield 'deck',block(-3.4,3.4,2.8,3,z,z+.25)
        yield 'stage',block(-3,3,y,y+.25,z*.8,(z+.25)*.8)
    for x in (-2,2):
        yield "joist",block(x-.23,x+.23,y-.25,y,-4,4)
        for z in (-3,3):
            yield from place(guide(level),x,z)
            yield 'post',block(x-.18,x+.18,y+.25,y+5,z-.18,z+.18)
        yield 'keta',block(x-.23,x+.23,y+5,y+5.4,-3.8,3.8)
    for turn in range(4):
        half,depth = (3,4.6) if turn%2==0 else (4.6,3)
        def screen():
            for h in (3,6.5,9.6):
                yield 'rail',block(-half,half,h,h+.3,depth-.14,depth+.14)
            for i in range(24):
                u = half*(i/12-1)
                yield color if i%3 else 'gold',block(u,u+half/12,3.3,6.5,depth-.06,depth+.06)
                yield 'lattice',block(u,u+.08,6.8,9.6,depth-.06,depth+.06)
                yield 'silk',block(u,u+half/12,y+.25,y+1,.74*depth,.74*depth+.08)
        yield from place(screen(),0,0,turn)
    for role,m in puppet(color):
        yield role,m.apply_translation([0,y+.25,0])
    yield from sori(4,5,3.85,3,y+5.25)
    yield 'gold',block(-.2,.2,y+8.25,y+8.65,-1.4,1.4)


def members():
    for x,h,color in [(-18,0,'indigo'),(0,3,'scarlet'),(18,1,'jade')]:
        yield from place(cart(h,color),x,-40)
    yield 'terrace',block(-30,30,0,4,-23,20)
    for i in range(20):
        yield 'tread',block(-5,5,0,4-.2*i,-23.5-.5*i,-23-.5*i)
    for spec in [(24,16,12,9,5),(18,10,23,13,10)]:
        for role,m in tier(*spec):
            if m.vertices[:,2].mean()<-15 and role in ('panel','renji'):
                continue
            yield role,m.apply_translation([0,4,0])
    yield 'ridge',block(-10,10,37,38,-1,1)
    for side in (-1,1):
        for j in range(12):
            z = j-13
            yield 'seat',block(*sorted([side*3,side*22]),4,4.5+j*.4,z,z+1)
