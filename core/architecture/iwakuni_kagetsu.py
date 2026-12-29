"""Kagetsu: imagined Nishiki moon festival promenade. X downstream procession, Y up."""
import numpy as np
from core.architectural_geometry import extrude_profile
from .garan import place, slope
from .kigumi import block
from .matsue_tsuki import tower


GRID = np.arange(-20,21,2)


def camber(x,rise):
    return np.interp(x,GRID,rise*(1-(GRID/20)**2))


def lamina(layer,rise):
    """Stagger seams five ways. Each butterfly sits wholly on one straight facet."""
    if layer not in range(5):
        raise ValueError('course')
    seams = [-20,*range(-19+layer*2,20,10),20]
    def bend(profile,depth):
        points = np.array(profile,dtype=float)
        points[:,1] += camber(points[:,0],rise)+layer*.4
        return extrude_profile(points,depth)

    def shoulder(x,side):
        if abs(x)==20:
            return [(x,0),(x,.4)]
        return [(x,0),(x,.14),(x+side*.38,.065),(x+side*.38,.335),(x,.26),(x,.4)]

    for i,(a,b) in enumerate(zip(seams,seams[1:])):
        stations = GRID[(GRID>a)&(GRID<b)]
        profile = ([(x,0) for x in stations]+shoulder(b,-1)+
                   [(x,.4) for x in stations[::-1]]+shoulder(a,1)[::-1])
        yield 'heel' if i%2 else 'shoe',bend(profile,.56)
        if b<20:
            yield 'butterfly',bend(shoulder(b,-1)[1:4]+shoulder(b,1)[4:1:-1],.72)


def bridge(rise):
    for z in range(-5,6):
        for j in range(5):
            for role,m in lamina(j,rise):
                yield role,m.apply_translation([0,0,z])
    for x in range(-20,20):
        def member(role,a,b,c,d,h,t):
            return slope(role,x+a,x+b,c,d,lambda u,w:camber(u,rise)+h,t)
        yield member('transom',0,.32,-6,6,2,.35)
        for j in range(4):
            yield member('board',j/4,(j+1)/4,-6,6,2.35,.15)
        for z in (-5.7,5.7):
            yield member('nuki',0,.2,z-.12,z+.12,2.5,1.55)
            for j in range(4):
                yield member('renji',.28+j*.2,.34+j*.2,z-.04,z+.04,2.5,1.15)
            for h in (.38,1.15):
                yield member('rail',0,1,z-.09,z+.09,2.5+h,.15)
            if x%4==0:
                yield member('lamp',-.16,.36,z-.26,z+.26,4.05,.66)
                yield member('cap',-.25,.45,z-.35,z+.35,4.71,.14)


def island(levels,left,right):
    for z in range(-20,21,4):
        for x in range(-8,9,4):
            yield 'ishi',block(x-.9,x+.9,-6,-4,z-.9,z+.9)
            yield 'pile',block(x-.5,x+.5,-4,1.35,z-.5,z+.5)
        yield 'tie',block(-10,10,1.35,1.95,z-.38,z+.38)
    for x in range(-9,10):
        yield 'runner',block(x-.18,x+.18,1.95,2.35,-22,22)
    for i in range(-88,88):
        yield 'board',block(-10,10,2.35,2.5,i/4,i/4+.25)
    for s in (-1,1):
        rise = left if s<0 else right
        if rise is None:
            continue
        for z in (-4,0,4):
            yield "pile",block(s*9.5-.5,s*9.5+.5,-6,-1,z-.5,z+.5)
        yield 'bed',block(s*9.5-.5,s*9.5+.5,-1,0,-6,6)
        seat = [(s*u,h) for u,h in [(10,-1),(11,-1),(11,camber(19,rise)),(10,0)]]
        yield 'seat',extrude_profile(seat,12)
        for z in (-4,0,4):
            yield 'pile',block(s*10.5-.5,s*10.5+.5,-6,-1,z-.5,z+.5)
    for s in (-1,1):
        for role,m in tower(levels):
            yield role,m.apply_translation([0,2.5,s*14])


def members():
    yield 'water',block(-166,166,-6,-5,-32,32)
    rises = [3,5,7,5,3]
    for i,rise in enumerate(rises):
        yield from place(bridge(rise),60*i-120,0)
    for i,n in enumerate((2,1,4,4,1,2)):
        yield from place(island(n,([None]+rises)[i],(rises+[None])[i]),60*i-150,0)
