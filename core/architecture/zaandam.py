"""Zaandam twin wind lofts and open ship cradle. Invented direct drive, Y up."""
from math import sin, cos, pi
import numpy as np
import trimesh
from .garan import place
from .kigumi import block
from .stave import _pierced, _round_stock as rod
from .zaan import rotor


def drive(angle):
    x,y = .85*cos(angle),9+.85*sin(angle)
    def corners(w,h):
        return [(-w,y-h),(w,y-h),(w,y+h),(-w,y+h)]
    yield 'crosshead',_pierced(corners(2.2,.7),corners(1.3,.36),-.3,.6)
    # Three bored pieces: flanges capture both faces of the sliding race.
    for role,z,w,d in [('slider',0,.36,.6),('lip',-.36,.5,.12),('lip',.36,.5,.12)]:
        m = trimesh.creation.annulus(.16,1,height=d,sections=32)
        a,b,_ = m.vertices.T
        outer = np.hypot(a,b)>.5
        m.vertices[outer,:2] *= (w/np.maximum(abs(a[outer]),abs(b[outer])))[:,None]
        yield role,m.apply_translation([x,y,z])
    yield 'pin',trimesh.creation.cylinder(.16,1,sections=32).apply_translation([x,y,0])
    yield 'web',block(-.24,1.09,-.24,.24,-.86,-.5).apply_transform(
        trimesh.transformations.rotation_matrix(angle,[0,0,1])).apply_translation([0,9,0])
    yield 'shaft',rod([0,9,-19.1],[0,9,-.86],.23)
    for s in (-1,1):
        u = 2*s
        yield 'stile',block(u-.2,u+.2,y-6.5,y-.7,-.28,.28)
        yield 'guide',block(u*1.2-.2,u*1.2+.2,.4,11.6,-.4,.4)
    yield 'heel',block(-2.2,2.2,y-6.9,y-6.5,-.3,.3)
    for i in range(-8,9):
        u = .19*i
        yield 'blade',block(u-.014,u+.014,y-6.5,y-.7,-.14,.14)
        for j in range(45):
            h = y-6.47+j*.126
            yield 'tooth',block(u-.013,u+.013,h,h+.06,.14,.21)


def loft(angle):
    yield from drive(angle)
    yield from place(rotor(angle),0,-17,scale=.3)
    for z in (-16,-8,-2):
        yield 'bearing',block(-.42,.42,.4,8.77,z-.33,z+.33)
    for j in range(128):
        yield 'board',block(-8,8,.1,.4,-16+j/4,-15.752+j/4)
    for z in range(-16,17,4):
        yield 'tie',block(-7.8,7.8,11.6,12,z-.23,z+.23)
        yield 'sill',block(-8,8,-.4,.1,z-.32,z+.32)
        yield 'king',block(-.18,.18,12,19.7,z-.18,z+.18)
        for s in (-1,1):
            x = s*7.5
            yield 'ishi',block(x-.6,x+.6,-1.4,-.4,z-.6,z+.6)
            yield 'mast',block(x-.28,x+.28,.4,11.6,z-.28,z+.28)
            yield 'brace',rod([x,8,z],[4*s,11.6,z],.19)
            yield 'strut',rod([4*s,12,z],[0,16,z],.16)
    for s in (-1,1):
        for j in range(46):
            for z in range(-16,16,4):
                if 10<=j<33 and z%12:
                    continue
                yield 'green',block(s*7.86-.08,s*7.86+.08,.4+j*.25,.645+j*.25,z,z+4)
        for j in range(32):
            w = min(8-j*.125,16-j*.5)
            yield 'green',block(-w,w,12+j*.25,12.245+j*.25,16.3*s-.07,16.3*s+.07)
        # Longitudinal seats bridge the bents. Plane their tops to the rafter soles.
        for u,base in [(7.4,12),(4,16)]:
            seat = block(s*u-.22,s*u+.22,base,base+1,-16.3,16.3)
            x,y,_ = seat.vertices.T
            top = y>base
            y[top] = (29-2*abs(x[top]) if u>6 else 20-.5*abs(x[top]))-.32
            yield 'purlin',seat
            if u==4:
                for z in range(-16,17,4):
                    yield 'stool',block(s*u-.2,s*u+.2,12,16,z-.18,z+.18)
        for a,b,h,p in [(0,6,20,.5),(6,8.5,17,2)]:
            def roof(x):
                return h-p*(abs(x)-a)
            for z in range(-16,17):
                beam = block(*sorted((s*a,s*b)),-.32,0,z-.14,z+.14)
                beam.vertices[:,1] += roof(beam.vertices[:,0])
                yield 'rafter',beam
            for j in range(int((b-a)*4)):
                x = a+j/4
                for i in range(136):
                    z = -17+i/4
                    m = block(*sorted((s*x,s*(x+.249))),0,.15,z,z+.248)
                    m.vertices[:,1] += roof(m.vertices[:,0])
                    yield 'tile' if i%5 else 'rust',m
            for z in (-17,17):
                yield 'fascia',rod([s*a,roof(a),z],[s*b,roof(b),z],.24)
    yield 'ridge',block(-.23,.23,20.15,20.55,-17,17)


def members(angle=.52):
    for s in (-1,1):
        yield from place(loft(angle+(s+1)*pi/2),16*s,0)
    yield 'keel',block(-.36,.36,-.65,0,-22,22)
    for z in range(-20,21):
        w = 6.6*(1-(z/22)**2)**.65
        yield 'crib',block(-8,8,-1.15,-.65,z-.21,z+.21)
        for s in (-1,1):
            last = [0,.16,z]
            for t in np.linspace(pi/24,pi/2,12):
                tip = [s*w*sin(t),.16+7*(1-cos(t)),z]
                yield 'rib',rod(last,tip,.16)
                last = tip
            if z>-20:
                prev = 6.6*(1-((z-1)/22)**2)**.65
                yield 'wale',rod([s*prev,7.16,z-1],last,.21)
