"""Tokushima indigo terraces. Imagined hinoki drying palace, metres Y up."""
from math import pi
import numpy as np
import trimesh
from .akita import rod
from .kigumi import block, solid, wedged_bent, _U, _V, _W
from .garan import slope


def pulley(turn=0):
    """Square split journal housings; oak straps retain the removable lower caps."""
    for z in (-.42,.42):
        for i in range(16):
            a = (i+_V)*pi/8
            dx,dy = np.cos(a),np.sin(a)
            r = .16*(1-_U)+.44*_U/np.maximum(abs(dx),abs(dy))
            yield 'stock' if i<8 else 'shoe',solid(np.column_stack((r*dx,r*dy,z+.24*(_W-.5))))
        for x in (-.5,.5):
            yield 'strap',block(x-.06,x+.06,-.44,1,z-.12,z+.12)
        yield 'heel',block(-.56,.56,-.58,-.44,z-.12,z+.12)
        yield 'neck',block(-.44,.44,.44,1,z-.12,z+.12)
    yield 'journal',trimesh.creation.cylinder(.16,1.26,sections=16)
    profile = [(.17,-.25),(.76,-.25),(.76,-.12),(.6,-.06),(.6,.06),(.76,.12),(.76,.25),(.17,.25),(.17,-.25)]
    wheel = trimesh.creation.revolve(profile,sections=48)
    yield 'wheel',wheel.apply_transform(trimesh.transformations.rotation_matrix(turn,[0,0,1]))


def lift(rise):
    """Paired falls. Relative to beam journal line; cloth and ballast trade travel."""
    if not 0 <= rise <= 7:
        raise ValueError('outside drying stroke')
    bar,weight = -9+rise,-2-rise
    for z in (-1.5,1.5):
        for role,m in pulley(-rise/.65):
            yield role,m.apply_translation([0,0,z])
        arc = [(.65*np.cos(t),.65*np.sin(t),z) for t in np.linspace(0,pi,25)]
        for a,b in zip(arc,arc[1:]):
            yield 'cord',rod(a,b,.05)
        for x,y in ((-.65,bar),(.65,weight)):
            yield 'fall',rod((x,y,z),(x,0,z),.05)
        yield 'ballast',block(.39,.91,weight-.95,weight,z-.26,z+.26)
    yield 'batten',block(-.75,-.55,bar-.2,bar,-1.8,1.8)
    for i in range(24):
        yield 'resist' if i%6 in (0,5) else 'indigo',block(-.68,-.62,bar-3.8,bar-.2,-1.2+i/10,-1.2+(i+1)/10)


def court(h,depth):
    yield 'ishi',block(-14,14,-depth,-.25,-24,24)
    for j in range(-96,96):
        yield 'board',block(-14,14,-.25,0,j/4,(j+1)/4)
    for z in range(-24,25,6):
        for radius,top in [(6,h),(12,10)]:
            yield from wedged_bent(radius,z,0,top)
        yield 'king',block(-.2,.2,h-.47,h+8,z-.2,z+.2)
        for s in (-1,1):
            yield 'strut',rod((0,h,z),(s*4,h+3,z),.22)
            yield 'arm',rod((s*6,14,z),(s*12,10,z),.24)
            for i in range(3):
                w = .45+i*.33
                yield 'capital',block(s*6-w,s*6+w,h+i*.3,h+i*.3+.3,z-.26,z+.26)
    for s in (-1,1):
        x = 3*s
        yield 'girder',block(x-.62,x+.62,15,15.7,-24,24)
        for z in range(-24,25,6):
            yield 'sling',block(x-.22,x+.22,15.7,h-.65,z-.2,z+.2)
        for i,z in enumerate(range(-21,22,6)):
            for role,m in lift((i*3+s)%8):
                yield role,m.apply_translation([x,14,z])
            cx = x-.65
            yield 'vat',trimesh.creation.annulus(1.84,2,1.5,sections=32).apply_transform(trimesh.transformations.rotation_matrix(-pi/2,[1,0,0])).apply_translation([cx,.75,z])
            yield 'dye',rod((cx,0,z),(cx,1.26,z),1.84)
        for r,base,top in ((6,h+.9,h+1.06),(12,10,10.16)):
            yield "plate",block(s*r-.22,s*r+.22,base,top,-24.3,24.3)
        for upper in (False,True):
            def roof(u,v):
                t = abs(u) if upper else abs(u)-6
                return (h+8-1.62*t+.074*t*t if upper else 14-.88*t+.04*t*t)+.08*np.maximum(abs(v)-20,0)**2
            for j in range(20):
                a,b = sorted((s*((0 if upper else 6)+.4*j),s*((0 if upper else 6)+.4*(j+1))))
                for k in range(-52,52):
                    yield slope('fascia' if j==19 else 'kawara',a,b,k/2,k/2+.5,roof,.15)
                    if k%4==0:
                        yield slope('rafter',a,b,k/2,k/2+.22,lambda u,v:roof(u,v)-.35,.35)
        for j in range(-96,96):
            yield 'renji',block(6*s-.08,6*s+.08,14.2,h-.65,j/4,j/4+.1)
        z = s*24.3
        for j in range(-29,30):
            x = .2*j
            yield 'gable',block(x-.1,x+.1,h,h+8-1.62*abs(x)+.074*x*x,z-.1,z+.1)
        yield 'crest',rod((0,h+2,z),(0,h+2,z+s*.4),1.48)
    for j in range(-52,52):
        yield slope('ridge',-.22,.22,j/2,j/2+.5,roof,.62)


def members():
    for i in range(-2,3):
        y = 8-4*abs(i)
        for role,m in court(19+y,y+1):
            yield role,m.apply_translation([30*i,y,-9*abs(i)])
        if i:
            s = np.sign(i)
            for j in range(24):
                z = -9*abs(i)+j*.4
                yield 'tread',block(30*i-15*s-1,30*i-15*s+1,-1,y+4*(j+1)/24,z,z+.4)
