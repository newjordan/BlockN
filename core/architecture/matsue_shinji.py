"""Matsue Tsuki: imagined moon banquet on a pile terrace at the linked keep. Y up."""
import numpy as np
import trimesh
from .garan import place
from .kigumi import block
from .mino import sleeve
from .renritsu import members as citadel
from .woolhall import cut_stock

STARTS = (-17, 2, 21, 40)
SPAN = 2.8


def hinge(w=.032):
    """One hinoki knuckle course. Cross-drill the projecting tongue beyond the stile."""
    eye = sleeve(.76,.081,.13,False,True)
    eye.vertices[:] = eye.vertices[:,[2,0,1]]
    yield 'eye',eye
    yield 'tongue',cut_stock([.13,.6-w,.6+w,.69],[-.15,.15],[-.055,-w,w,.055],
                             lambda i,j,k:(i,k)!=(1,1))
    yield 'stile',cut_stock([.33,.56],[-.4,-.15,.15,.4],[-.1,-.055,.055,.1],
                            lambda i,j,k:(j,k)!=(1,1))
    yield 'drift',block(.6-w,.6+w,-.26,.26,-w,w)


def leaf(k):
    yield 'pivot',trimesh.creation.cylinder(radius=.077,height=4.2,sections=48).apply_transform(
        trimesh.transformations.rotation_matrix(np.pi/2,[1,0,0])).apply_translation([0,2.1,0])
    for end in (0,1):
        for i in range(5):
            if i%2==end:
                for role,m in place(hinge(),SPAN*end,0,2*end):
                    yield role,m.apply_translation([0,.5+.8*i,0])
            else:
                x = SPAN-.56 if end else .33
                yield 'stile',block(x,x+.23,.1+.8*i,.9+.8*i,-.1,.1)
        x = SPAN-.76 if end else .69
        yield 'rim',block(x,x+.07,.1,4.1,-.08,.08)
        for y in (.12,3.94):
            yield "link",block(.56,.69,y,y+.14,-.08,.08).apply_translation([end*(SPAN-1.25),0,0])
            if end:
                continue
            yield "rail",block(.76,SPAN-.76,y,y+.14,-.08,.08)
    # Strips of gold leaf against a rolling three-colour lake; split at the lunar limb.
    for i in range(20):
        x = .76+.064*i
        u = k*SPAN+x+.032
        h = .98+.27*np.sin(2*u)+.15*np.cos(3*u)
        yield 'lake',block(x,x+.064,.26,h,-.03,.03)
        yield 'foam',block(x,x+.064,h,h+.08,-.03,.03)
        d = 1.18**2-(u-7)**2
        cuts = [h+.08,3.94]
        if d>0:
            cuts[1:1] = [2.68-np.sqrt(d),2.68+np.sqrt(d)]
        for j,(a,b) in enumerate(zip(cuts,cuts[1:])):
            yield 'moon' if j==1 else 'night',block(x,x+.064,a,b,-.03,.03)
    if k==5:
        yield 'finial',trimesh.creation.cylinder(radius=.077,height=4.2,sections=48).apply_transform(
            trimesh.transformations.rotation_matrix(np.pi/2,[1,0,0])).apply_translation([SPAN,2.1,0])


def moving():
    for x in STARTS:
        for k in range(6):
            yield from place(leaf(k),x+k*SPAN,-22)


def members():
    yield 'water',block(-29,69,-3.4,-3,-34,55)
    yield 'island',block(-19,59,-3,0,-16,51)
    yield from citadel()
    for x in range(-18,59,4):
        for z in (-28,-23,-18):
            yield 'pile',block(x-.24,x+.24,-3,-.6,z-.24,z+.24)
        yield 'joist',block(x-.21,x+.21,-.6,-.2,-30,-16)
    for i in range(56):
        z = -30+.25*i
        yield 'board',block(-19,59,-.2,0,z,z+.248)
    for x in STARTS:
        for j in range(6):
            a = x+.7+j*2.8
            yield 'tatami',block(a,a+2.65,0,.07,-28,-26.6)
    yield from moving()
