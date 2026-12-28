"""Taki — paired cliff halls and a hanging span before three falls. Y up, metres."""
from . import kondo
from .garan import place
from .kigumi import block
from .uto import bored


def saddle():
    """Fork hung from the girder, with transverse oak pin through all three leaves."""
    for role,a,b in [('ear',-.49,-.21),('tongue',-.21,.21),('ear',.21,.49)]:
        bottom,top = (-.55,.6) if role=='ear' else (-.75,.46)
        m = bored(-.16,.16,bottom/3,top/3,a,b,0)
        yield role,m.apply_scale([3,3,1])
    yield 'pin',block(-.12,.12,-.12,.12,-.7,.7)


def fan():
    yield 'girder',block(3.5,20,-1,-.55,-.51,.51)
    for j in range(4):
        x = 4+j*4
        for role,m in saddle():
            yield role,m.apply_translation([x,-1.6,0])
        # Plumb seat under the tongue, bevelled into the descending strut.
        pitch = (14-1.5*j)/(20-x)
        seat = block(x-.48,x+.48,-5,-2.35,-.21,.21)
        v = seat.vertices
        mask = v[:,1]<-3
        v[mask,1] += (.48-(v[mask,0]-x))*pitch
        yield 'seat',seat
        arm = block(x-.48,20,-5.8,-5,-.21,.21)
        arm.vertices[:,1] -= (arm.vertices[:,0]-x-.48)*pitch
        yield 'strutarm',arm


def crossing():
    for s in (-1,1):
        for z in (-3,3):
            yield from place(fan(),0,z,0 if s>0 else 2)
            x = s*4
            yield 'mast',block(x-.25,x+.25,-.2,5,z-.22,z+.22)
            stay = block(*sorted((x,s*20)),5,5.16,z-.1,z+.1)
            stay.vertices[:,1] -= (abs(stay.vertices[:,0])-4)*5/16
            yield 'stay',stay
    for z in (-3,3):
        for i in range(-16,16):
            a = i/4
            rope = block(a,a+.25,2,2.16,z-.1,z+.1)
            rope.vertices[:,1] += 3*(rope.vertices[:,0]/4)**2
            yield 'rope',rope
        for i in range(-3,4):
            yield 'hanger',block(i-.06,i+.06,-.2,2+3*(i/4)**2,z-.06,z+.06)
        for s in (-1,1):
            yield 'rail',block(-20,20,.98,1.12,z*s*.03+z*.84-.04,z*s*.03+z*.84+.04)
        for i in range(-20,21,2):
            yield 'baluster',block(i-.07,i+.07,0,.98,z*.84-.14,z*.84+.14)
    for x in range(-20,21):
        yield 'bearer',block(x-.14,x+.14,-.55,-.2,-3.45,3.45)
    for i in range(-80,80):
        yield 'deck',block(i*.25,i*.25+.248,-.2,0,-2.74,2.74)


def falls():
    yield 'pool',block(-20,20,-24,-22,-18,6)
    for i in range(3):
        z,h,w = 6+8*i,-10+12*i,13-3*i
        yield 'ishi',block(-20,20,-24,h-.4,z,z+8)
        yield 'pool',block(-w,w,h-.4,h,z,z+8)
        for s in (-1,1):
            for j in range(w,20):
                yield 'ishi',block(*sorted((s*j,s*(j+1))),h-.4,h+1+(j*7%5),z,z+8)
        for j in range(-2*w,2*w):
            x = j*.5
            reach = 1.6+.14*(j*3%7)
            for k in range(8):
                water = block(x,x+.5,h-12*((k+1)/8)**2,h-12*(k/8)**2,z-.3,z)
                v = water.vertices
                v[:,2] -= reach*((h-v[:,1])/12)**.5
                yield ('water' if j%3 else 'spray'),water
            yield 'foam',block(x,x+.5,h-12,h-11.65+.09*(j%5),z-reach-1,z-reach+.25)


def members():
    yield from falls()
    yield from crossing()
    for s in (-1,1):
        for j in range(6):
            for k in range(9):
                z = k*5-22
                yield 'ishi',block(*sorted((20*s,s*(40+(k*7+j)%4))),-24+4*j,-20+4*j,z,z+5)
        yield from place(kondo.members(),31*s,0,1 if s<0 else 3,.68)
