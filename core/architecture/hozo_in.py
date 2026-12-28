"""Three sacred repositories on one high dais. Y up, metres."""
import numpy as np
from .azekura import _lapped_log, WALL
from .garan import place
from .kigumi import block, mitesaki, sori


def course(i):
    # Reverse both lap ownership and the sloping bearing every course.
    for axis in ('x','z'):
        outer, span = (9,6) if axis=='x' else (6,9)
        for s in (-1,1):
            runs = [(-span-.46,span+.46)]
            if axis=='z' and s<0 and i<12:
                runs = [(-span-.46,-1.8),(1.8,span+.46)]
            for a,b in runs:
                m = _lapped_log(axis,s,outer,span,a,b,0,.36,(axis=='x')==bool(i%2))
                x,y,z = m.vertices.T
                seat = np.isclose(y,.18)&(abs(x)>=9-WALL-1e-6)&(abs(x)<=9)&(abs(z)>=6-WALL-1e-6)&(abs(z)<=6)
                y[seat] += (-1)**i*.5*(abs(x[seat])-9+WALL/2)
                yield 'side' if axis=='x' else 'aze',m.apply_translation([0,6+.36*i,0])


def vault():
    for i in range(30):
        yield from course(i)
    for s in (-1,1):
        x = 1.62*s
        yield 'jamb',block(x-.18,x+.18,6,10.32,-6.14,-5.57)
        for j in range(8):
            yield 'leaf',block(*sorted((s*j*.18,s*(j+1)*.18)),6,10.32,-5.98,-5.79)
        for h in (6.6,8,9.7):
            yield 'gilt',block(*sorted((.08*s,1.44*s)),h,h+.17,-6.08,-5.98)
        yield 'plate',block(-9.4,9.4,16.8,17.2,5.86*s-.25,5.86*s+.25)
        # Stepped banks of bound sutra cases in lacquer cradles.
        for j in range(6):
            x = s*(2+j*1.1)
            h = 6.5+j*.68
            for z in range(-4,5,2):
                yield 'leg',block(x-.2,x+.2,6,h,z-.14,z+.14)
            yield 'altar',block(x-.53,x+.53,h,h+.14,-4.6,4.6)
            for k in range(-12,13):
                z = k*.36
                yield 'case',block(x-.42,x+.42,h+.14,h+.42,z-.14,z+.14)
                for d in (-.29,.29):
                    yield 'gilt',block(x+d-.04,x+d+.04,h+.42,h+.46,z-.14,z+.14)
    for x in range(-9,10):
        yield 'tie',block(x-.15,x+.15,17.2,17.6,-7,7)
    for z in (-5.86,5.86):
        yield 'purlin',block(-9.3,9.3,17.6,18.26,z-.22,z+.22)
    yield from sori(12,9,8.8,6,17.3,19)
    yield 'ridge',block(-3.6,3.6,23.3,24,-.36,.36)


def stair():
    for j in range(30):
        z = -24+.4*j
        y = .2*j
        yield 'tread',block(-3,3,y,y+.2,z,z+.4)
        if j:
            yield 'bed',block(-3,3,y-.2,y,z,z+.4)
    for x in (-2.7,-1,1,2.7):
        for j in range(2,30):
            z = -24+.4*j
            yield 'post',block(x-.14,x+.14,0,(j-1)*.2,z+.05,z+.35)
        if abs(x)>2:
            for j in range(30):
                z = -24+.4*j
                y = (j+1)*.2
                yield 'baluster',block(x-.06,x+.06,y,y+1,z+.14,z+.26)
                rail = block(x-.09,x+.09,y+.97,y+1.12,z,z+.4)
                rail.vertices[:,1] += (rail.vertices[:,2]-z-.2)*.5
                yield 'rail',rail
    for r,y in ((5,12),(3,19)):
        for s in (-1,1):
            for x in (-r,r):
                z = -18+s*r
                yield 'column',block(x-.33,x+.33,0 if r==5 else 14.4,y-2.5,z-.33,z+.33)
                yield from mitesaki(x,y-2.5,z,s)
            yield 'lintel',block(-r-.5,r+.5,y-.7,y,-18+s*r-.32,-18+s*r+.32)
            yield 'binder',block(s*r-.24,s*r+.24,y,y+.4,-18-r,-18+r)
            if r==5:
                for z in (-21,-15):
                    yield 'strut',block(s*r-.24,s*r+.24,y+.4,14,z-.24,z+.24)
            else:
                yield 'renji',block(-3,3,14.4,16.5,-18+s*r-.09,-18+s*r+.09)
        yield from place(sori(r+2.6,r+2.6,4.6,2 if r==5 else 5,y,12),0,-18)
    yield 'deck',block(-5.3,5.3,14,14.4,-21.4,-14.6)
    yield 'crest',block(-1,1,24,24.5,-19,-17)
    yield 'spire',block(-.21,.21,24.5,28,-18.21,-17.79)


def members():
    for x in range(-38,39,4):
        for z in range(-11,9,3):
            yield 'ishi',block(x-.75,x+.75,0,.5,z-.75,z+.75)
            yield 'stilt',block(x-.43,x+.43,.5,5,z-.43,z+.43)
        yield 'girder',block(x-.28,x+.28,5,5.5,-12,8)
    for j in range(40):
        z = -12+j*.5
        yield 'joist',block(-39,39,5.5,5.8,z+.14,z+.36)
    for j in range(-195,195):
        yield 'board',block(j*.2,(j+1)*.2,5.8,6,-12,8)
    for x in (-28,0,28):
        yield from place(vault(),x,0)
    for x in (-14,14):
        yield from place(stair(),x,0)
