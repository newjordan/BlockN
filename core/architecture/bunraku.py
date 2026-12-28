"""Imagined ningyō jōruri playhouse. Y up; two indexed trap positions, metres."""
from math import pi
import trimesh
from .kabuki import revolve
from .kigumi import block, mitesaki, sori, wedged_bent
from .garan import place


def trap(high=False):
    """Withdraw both horizontal oak dogs before hoisting. Two fixed windows
    per cheek; one travelling window per ram. Dogs bear directly on sills."""
    h = 1.5 if high else 0
    for x in (-1,1):
        for z,t in ((-.65,-.3),(.3,.65),(-.3,.3)):
            moving = z == -.3
            role = 'ram' if moving else 'guide'
            a,b = (h,2.75+h) if moving else (0,2.6)
            for u,v in ((x-.34,x-.13),(x+.13,x+.34)):
                yield role,block(u,v,a,b,z,t)
            windows = [.55+h] if moving else [.55,2.05]
            for y in windows:
                yield role,block(x-.13,x+.13,a,y,z,t)
                a = y+.24
            yield role,block(x-.13,x+.13,a,b,z,t)
        yield 'dog',block(x-.13,x+.13,.55+h,.79+h,-.94,.82)
        yield 'grip',block(x-.23,x+.23,.45+h,.89+h,-1.06,-.94)
    yield 'lift',block(-1.96,1.96,2.75+h,3+h,-1.96,1.96)
    for j in range(14):
        yield 'blind',block(-1.9+j*.27,-1.64+j*.27,3+h,3.78+h,-1.85,-1.76)


def scenery(angle, opening):
    """Two tracked leaves inside the five metre swept radius."""
    if not 0 <= opening <= 1:
        raise ValueError('screen travel')
    turn = trimesh.transformations.rotation_matrix(-angle,[0,1,0])
    def panel(role,*bounds):
        return role,block(*bounds).apply_transform(turn)
    for x in (-4.65,4.65):
        yield panel('jamb',x-.15,x+.15,3,10,-.22,.22)
    for y in (3,9.8):
        yield panel('track',-4.5,4.5,y,y+.2,-.22,.22)
    for s in (-1,1):
        for i in range(14):
            x = s*(opening+.125+.25*i)
            yield panel('silk',x-.125,x+.125,3.2,9.8,-.07,.07)
            for j in range(24):
                y = 3.2+.275*j
                # Gold moon against indigo and a rising stepped pine silhouette.
                role = 'moon' if (i-5)**2+(j-16)**2<21 else 'pine' if j<3+i//2 else 'sky'
                yield panel(role,x-.119,x+.119,y,y+.265,-.11,-.07)
            yield panel('batten',x-.02,x+.02,3.2,9.8,.07,.14)


def stage(angle, opening):
    yield from place(revolve(angle),0,-10)
    yield from scenery(angle,opening)
    for s in (-1,1):
        yield from place(trap(s==1),9*s,0)
    for j in range(48):
        z = j*.5-6
        spans = [(6,7),(11,20)] if -2<=z<2 else [(6,20)] if z<6 else [(0,20)]
        for a,b in spans:
            for x,u in ((a,b),(-b,-a)):
                yield 'deck',block(x,u,2.75,3,z,z+.5)
    for x in (-19,-15,-11.3,-6.5,6.5,11.3,15,19):
        yield 'bearer',block(x-.19,x+.19,2.35,2.75,-6,18)
        for z in range(-5,18,4):
            yield 'foot',block(x-.18,x+.18,0,2.35,z-.18,z+.18)
    for z in (7,11,15,17):
        yield 'bearer',block(-6.31,6.31,2.35,2.75,z-.18,z+.18)
    for i in range(11):
        z = -7-i
        for x in (-14,-7,0,7,14):
            yield 'seat',block(x-3,x+3,0,.7+i*.23,z-.8,z)


def galleries():
    # Three parallel flights along the back of the stage; bottom flight from deck.
    for i,(base,top) in enumerate(((3,6),(6,10),(10,14))):
        x = -19+4*i
        for j in range(20):
            y = base+(top-base)*(j+1)/20
            tread = block(x,x+2,y-.14,y,4.25+j*.3,4.55+j*.3)
            tread.vertices[[0,1,4,5],1] -= (4.55+j*.3-tread.vertices[[0,1,4,5],2])*(top-base)/6
            yield 'stair',tread
        for u in (x,x+1.8):
            beam = block(u,u+.2,base-.43,base-.14,4.25,10.25)
            beam.vertices[:,1] += (beam.vertices[:,2]-4.25)*(top-base)/6
            yield 'stringer',beam
        if i:
            yield 'landing',block(x,x+2,base-.18,base,3,4.25)
            yield 'returnwalk',block(x-1,x,base-.18,base,3,10.25)
            for z in (3.2,7,9.6):
                yield 'prop',block(x-.7,x-.3,3,base-.18,z-.15,z+.15)
    for x in range(-20,21,4):
        for z in (10,16):
            yield 'gallerypost',block(x-.2,x+.2,3,17,z-.2,z+.2)
        for y in (6,10,14):
            yield 'ledger',block(x-.18,x+.18,y-.54,y-.18,10.2,15.8)
    for y in (6,10,14):
        for j in range(22):
            yield 'walk',block(-20.2,20.2,y-.18,y,10.25+j*.25,10.5+j*.25)
        gaps = {6:[(-19,-17),(-16,-15)],10:[(-15,-13),(-12,-11)],14:[(-11,-9)]}[y]
        start = -20
        for a,b in gaps:
            yield 'rail',block(start,a,y+1,y+1.15,10.26,10.41)
            start = b
        yield 'rail',block(start,20,y+1,y+1.15,10.26,10.41)
        for i in range(160):
            x = -20+i*.25
            if any(a<=x<b for a,b in gaps):
                continue
            yield 'picket',block(x,x+.08,y,y+1,10.29,10.38)


def members(angle=pi/9, opening=.75):
    yield from stage(angle,opening)
    yield from galleries()
    for z in range(-18,19,3):
        yield from wedged_bent(23,z,0,17)
        for x in (-23,23):
            yield from mitesaki(x,17,z,1 if z>=0 else -1)
    for z in (-18,18):
        for x in range(-20,21,4):
            for a,b in ([(0,2.75),(3,16.17),(16.53,17)] if z>0 else [(0,16.17),(16.53,17)]):
                yield 'pillar',block(x-.28,x+.28,a,b,z-.28,z+.28)
            yield from mitesaki(x,17,z,z//18)
        yield 'plate',block(-24,24,18.8,19.15,z-.25,z+.25)
        for j in range(88):
            x = -22+j*.5
            yield 'curtain',block(x,x+.49,10,16,-18.7,-18.5) if z<0 else block(x,x+.49,3,16,18.4,18.6)
    for x in (-23,23):
        yield 'plate',block(x-.25,x+.25,18.8,19.15,-17.75,17.75)
    yield from sori(27,22,10,4,18.45,18)
    for z in (-12,12):
        for x in range(-16,17,2):
            yield 'lantern',block(x-.18,x+.18,22.45,25,z-.18,z+.18)
            if x<16:
                yield 'paper',block(x+.18,x+1.82,22.45,25,z-.05,z+.05)
        yield 'ridge',block(-17,17,25,25.4,z-.22,z+.22)
    for x in (-17,17):
        for j in range(12):
            yield 'paper',block(x-.09,x+.09,22.45,25,-12+j*2,-10+j*2)
    yield from sori(19,14,13.9,6,24.9,22)
    yield 'ridge',block(-5.5,5.5,30.9,31.5,-.21,.21)
