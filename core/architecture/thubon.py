"""Thu Bồn delta: conjectural Hội An three-way guild bridge, Y up in metres."""
from math import pi, sqrt
import numpy as np
from trimesh.transformations import rotation_matrix
from .garan import place
from .hoian import gallery
from .kigumi import block, solid, _U, _V, _W


def shoe():
    """Two undercut tails expanded against cheek rails by a longitudinal drift."""
    z = _W-.5
    gap = .16+.08*z
    flare = .7-.24*_V
    yield 'drift',solid(np.column_stack(((2*_U-1)*gap,_V-1,z)))
    for s in (-1,1):
        t = _U if s>0 else 1-_U
        for role,a,b in [('tail',gap,flare),('jaw',flare,1)]:
            yield role,solid(np.column_stack((s*(a+(b-a)*t),_V-1,z)))
        yield 'heel',block(*sorted((0,s)),0,1,-.5,.5)
    yield 'sole',block(-1,1,-1.4,-1,-.5,.5)


def rib():
    for s in (-1,1):
        yield from place(shoe(),s*17,0)
        yield 'pile',block(s*17-1,s*17+1,-5,-1.4,-.6,.6)
    for i in range(-16,16):
        x = i+_U
        y = 6*(1-x*x/256)
        yield 'arch',solid(np.column_stack((x,y+_V,_W-.5)))
        u = i+.34+.32*_U
        foot = 7-6*(i*i+(2*i+1)*(u-i))/256
        yield 'web',solid(np.column_stack((u,foot+(8-foot)*_V,.5*_W-.25)))
    for x in (-17,17):
        yield 'web',block(x-.32,x+.32,1,8,-.32,.32)
    yield 'chord',block(-18,18,8,8.5,-.42,.42)


def crossing():
    for z in (-4,-2,0,2,4):
        yield from place(rib(),0,z)
    for i in range(-72,72):
        yield 'board',block(i/4,(i+1)/4,8.5,8.8,-5,5)
    for role,m in gallery(36,6,5,3):
        yield role,m.apply_translation([0,8.8,0])
    yield 'quay',block(18,38,-5,8.5,-15,15)
    for i in range(-60,60):
        yield 'board',block(18,38,8.5,8.8,i/4,(i+1)/4)
    for role,m in place(gallery(32,9,7,5),28,0,1):
        yield role,m.apply_translation([0,8.8,0])


def sector():
    # Slice the hexagonal deck and roofs on identical 60 degree mitre planes.
    for i in range(48):
        x = .5+11.5*(i+_U)/48
        yield 'board',solid(np.column_stack((x,8.5+.3*_V,x*(2*_W-1)/sqrt(3))))
    for r in (4,10):
        for s in (-1,1):
            z = s*r*.44
            yield 'pier',block(r-.4,r+.4,-5,8,z-.4,z+.4)
            yield 'column',block(r-.32,r+.32,8.8,43 if r==4 else 18,z-.32,z+.32)
        yield 'sill',block(r-.42,r+.42,8,8.5,-r*.55,r*.55)
    for k in range(4):
        h = 18+7*k
        radius = 15-2*k
        inner = 10-2*k
        yield 'beam',block(3.6,inner+2,h-.64,h,-.26,.26)
        yield 'tie',block(3.7,4.3,h-.64,h,-2.25,2.25)
        yield 'lintel',block(inner-.26,inner+.26,h-.64,h,-inner*.56,inner*.56)
        if k:
            # Carry the previous tier's inner curb up to this tier's tie ring.
            r = inner+2
            yield 'ring',block(r-.27,r+.27,h-.64,h,-r*.56,r*.56)
            yield 'curb',block(r-.27,r+.27,h-4,h-3.68,-r*.56,r*.56)
            for s in (-1,1):
                z = s*.44*r
                yield 'column',block(r-.25,r+.25,h-3.68,h-.64,z-.25,z+.25)
        for i in range(32):
            u = (i+_W)/16-1
            for j in range(12):
                t = (j+1-_U)/12
                x = radius-(5 if k<3 else 8.5)*t
                y = h+(3 if k<3 else 6)*(.4*t+.6*t*t)+2*u**8*(1-t)**2
                yield 'kawara',solid(np.column_stack((x,y+.18*_V,x*u/sqrt(3))))
                if j==0:
                    yield 'trim',solid(np.column_stack((x,y-.26+.26*_V,x*u/sqrt(3))))
                if i%2==0:
                    yield 'rafter',solid(np.column_stack((x,y-.3+.3*_V,x*(u-.04*_W)/sqrt(3))))
        if k<3:
            for i in range(-16,16):
                z = (i+.5)*inner*.067
                yield 'screen',block(inner-.06,inner+.06,h+3.32,h+6.36,z-.07,z+.07)


def members():
    yield 'mast',block(-.5,.5,-5,49,-.5,.5)
    for i in range(6):
        turn = rotation_matrix(i*pi/3,[0,1,0])
        for role,m in sector():
            yield role,m.apply_transform(turn)
        if i%2==0:
            for role,m in place(crossing(),30,0):
                yield role,m.apply_transform(turn)
