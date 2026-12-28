"""Sado-inspired mine drainage hall. Metres, Y up, twin offset slider cranks."""
from math import cos, sin, sqrt, pi, asin, tan
import trimesh
from trimesh.transformations import rotation_matrix
from .bonsho import rod
from .garan import slope
from .kigumi import block


def drive(angle):
    # Local origin at axle. The pitman has 12 m between eyes.
    x,y = 2*cos(angle),2*sin(angle)
    bottom = y-sqrt(144-x*x)
    crank = rotation_matrix(angle,[0,0,1])
    yield 'axle',rod([0,0,-2.6],[0,0,3.6],.5)
    yield 'crank',block(-.5,2.5,-.46,.46,-3,-2.6).apply_transform(crank)
    link = rotation_matrix(-asin(x/12),[0,0,1])
    link[:2,3] = [x,y]
    yield 'pitman',block(-.19,.19,-11.53,-.47,-3.38,-3.02).apply_transform(link)
    for u,v in ((x,y),(0,bottom)):
        eye = trimesh.creation.annulus(.204,.51,height=.4,sections=48)
        yield 'eye',eye.apply_translation([u,v,-3.2])
        yield 'pin',rod([u,v,-3.56],[u,v,-3],.2)
        yield 'head',rod([u,v,-3.66],[u,v,-3.56],.33)
    yield 'plunger',block(-.35,.35,bottom-8,bottom+.4,-3,-2.6)


def wheel(angle):
    yield from drive(angle)
    for z in (-1.4,1.4):
        for j in range(16):
            turn = rotation_matrix(angle+j*pi/8,[0,0,1])
            yield 'spoke',block(.48,7.21,-.13,.13,z-.14,z+.14).apply_transform(turn)
        for i in range(96):
            rim = block(7.2,7.6,-1,1,z-.2,z+.2)
            rim.vertices[:,1] *= rim.vertices[:,0]*tan(pi/96)
            yield 'rim',rim.apply_transform(rotation_matrix(angle+i*pi/48,[0,0,1]))
    for i in range(96):
        turn = rotation_matrix(angle+i*pi/48,[0,0,1])
        yield 'tread',block(7.26,7.38,-.21,.21,-1.2,1.2).apply_transform(turn)
    for z in (-1.95,2.3):
        yield 'mast',block(-.59,.59,0,22.5,z-.28,z+.28).apply_translation([0,-23,0])
    for s in (-1,1):
        yield 'guide',block(*sorted((s*.36,s*.55)),-18,-15,-3.1,-2.5)
    for i in range(36):
        stave = block(.56,.7,-23,-18,-.048,.048)
        stave.apply_transform(rotation_matrix(i*pi/18,[0,1,0]))
        yield 'barrel',stave.apply_translation([0,0,-2.8])


def galleries(a,b,c,d):
    for x in range(a,b+1,4):
        for z in (c,d):
            yield 'post',block(x-.24,x+.24,0,32,z-.24,z+.24)
        for h in range(2,31,4):
            yield 'beam',block(x-.18,x+.18,h-.42,h,c-.6,d+.6)
            if x==b:
                continue
            for j in range(16):
                yield 'board',block(x+j/4,x+j/4+.246,h,h+.13,c,d)
            for z in (c,d):
                for y in (.55,1.15):
                    yield 'nuki',block(x,x+4,h+y,h+y+.13,z-.08,z+.08)
                for j in range(1,12):
                    u=x+j/3
                    yield 'rail',block(u-.045,u+.045,h+.13,h+1.15,z-.045,z+.045)
            # lined race along inner edge
            yield 'race',block(x,x+4,h+.13,h+.27,c+.4,c+1.6)
            for z in (c+.4,c+1.48):
                yield 'lip',block(x,x+4,h+.27,h+.75,z,z+.12)


def members():
    for i,x in enumerate((-10,10)):
        for role,m in wheel(i*pi+.6):
            yield role,m.apply_translation([x,23,0])
    yield from galleries(-32,32,6,10)
    for a in (-32,20):
        yield from galleries(a,a+12,-10,4)
    for x in range(-32,33,4):
        if abs(x)<20:
            yield 'post',block(x-.24,x+.24,0,32,-10.24,-9.76)
        yield 'tie',block(x-.25,x+.25,32,32.6,-11,11)
        yield 'king',block(x-.24,x+.24,32.6,39,-.24,.24)
    for s in (-1,1):
        def roof(x,z):
            return 39-.68*abs(z)+.021*z*z+.04*(abs(x)-28).clip(min=0)**2
        for x in range(-32,33,4):
            for z in range(2,11,2):
                yield "strut",block(x-.13,x+.13,32.6,39-.68*z+.021*z*z+.04*max(abs(x)-28,0)**2,s*z-.14,s*z+.14)
        for x in range(-34,35):
            for i in range(13):
                yield slope('rafter',x-.09,x+.09,*sorted((s*i,s*(i+1))),roof,.32)
        for i in range(26):
            for j in range(272):
                x = j/4-34
                yield slope('kawara',x,x+.248,*sorted((s*i/2,s*(i+1)/2)),
                            lambda u,v:roof(u,v)+.32,.12+.035*(j%2))
    yield 'ridge',block(-34,34,39.46,40,-.28,.28)
