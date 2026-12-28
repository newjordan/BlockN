"""Mawari — twin counter-turning mountain stages, metres, Y up."""
from math import pi, sin, cos
import trimesh
from .uto import bored
from .kigumi import block, sori, wedged_bent, mitesaki
from .garan import place


def bogie():
    """Square-ended fixed spindle; the roller alone turns on its round waist."""
    yield 'sole',block(-.52,.52,0,.25,-1,1)
    for s in (-1,1):
        a,b = sorted((s*.36,s*.76))
        cheek = bored(-.18,.18,-.375,.15,a,b,0).apply_scale([2,2,1])
        yield 'fork',cheek.apply_translation([0,1,0])
        yield 'tenon',block(-.08,.08,.92,1.08,*sorted((s*.36,s*.94)))
    yield 'journal',trimesh.creation.cylinder(.12,.72,sections=32).apply_translation([0,1,0])
    yield 'roller',trimesh.creation.annulus(.125,.55,.6,sections=32).apply_translation([0,1,0])


def truss():
    for y in (1.85,3.45):
        yield 'chord',block(-.135,.135,y,y+.3,1,8.96)
    for i in range(5):
        z = 1+i*1.92
        yield 'web',block(-.12,.12,2.15,3.45,z,z+.24)
        if i<4:
            brace = block(-.1,.1,2.15,2.38,z+.24,z+1.92)
            v = brace.vertices
            t = (v[:,2]-z-.24)/1.68
            v[:,1] += 1.07*(t if i%2 else 1-t)
            yield 'diagonal',brace


def turn(stock, angle):
    matrix = trimesh.transformations.rotation_matrix(angle,[0,1,0])
    for role,m in stock:
        yield role,m.apply_transform(matrix)


def disk(angle):
    def strip(i,r,R,y,h,square=False,outer=False):
        mesh = block(0,1,y,h,0,1)
        for v in mesh.vertices:
            a = (i+v[2])*pi/48
            x,z = sin(a),cos(a)
            d = R if v[0] else r
            if (outer if v[0] else square):
                d /= max(abs(x),abs(z))
            v[0],v[2] = d*x,d*z
        mesh.invert()  # Increasing azimuth maps local +Z toward +X.
        return mesh

    yield 'pivot',trimesh.creation.cylinder(.72,3.75,sections=32).apply_transform(
        trimesh.transformations.rotation_matrix(pi/2,[1,0,0])).apply_translation([0,1.875,0])
    for i in range(24):
        yield from turn(place(bogie(),0,7),i*pi/12)
    for i in range(96):
        yield 'apron',strip(i,9.04,10,3.75,4,outer=True)

    def moving():
        yield 'boss',block(-1,1,3.75,4,-1,1)
        for i in range(96):
            yield 'race',strip(i,6.55,7.45,1.55,1.85)
            for j in range(16):
                yield 'board',strip(i,1+j*.5,1.5+j*.5,3.75,4,j==0)
        for i in range(20):
            yield from turn(truss(),i*pi/10)
        # Two back-to-back sets: vermilion sun and a silver crescent.
        for i in range(48):
            x = (i-24)*.32
            yield 'screen',block(x,x+.32,4,12,-.12,.12)
            for j in range(25):
                d = (i-23.5)**2+(j-13)**2
                for s in (-1,1):
                    lit = d<90 and (s<0 or (i-20)**2+(j-16)**2>74)
                    role = ('sun' if s<0 else 'moon') if lit else ('silk' if s<0 else 'night')
                    yield role,block(x,x+.316,4+j*.32,4.316+j*.32,*sorted((s*.12,s*.16)))
    yield from turn(moving(),angle)


def gable(width,base,rise):
    for s in (-1,1):
        for i in range(20):
            a,b = sorted((s*width*i/20,s*width*(i+1)/20))
            for j in range(64):
                z = j*.5-16
                tile = block(a,b,base,base+.22,z,z+.5)
                v = tile.vertices
                v[:,1] += rise*(1-abs(v[:,0])/width)**1.35
                yield 'kawara',tile
            for z in (-15,14.8):
                wall = block(a,b,base-.4,base,z,z+.2)
                v = wall.vertices
                top = v[:,1]>base-.2
                v[top,1] += rise*(1-abs(v[top,0])/width)**1.35
                yield 'gable',wall
    for z in range(-12,13,3):
        yield 'king',block(-.18,.18,base,base+rise,z-.15,z+.15)
    yield 'ridge',block(-.29,.29,base+rise,base+rise+.6,-16.5,16.5)


def members(angle=pi/7):
    yield 'ishi',block(-31,31,-4,0,-25,25)
    for s in (-1,1):
        yield from place(disk(s*angle),10*s,10)
        for j in range(60):
            z = -10+j*.5
            yield 'wing',block(*sorted((20*s,25*s)),3.75,4,z,z+.5)
        for x in (s*19.6,s*10,s*.4,s*24):
            for z in (.4,10,19.6):
                if abs(x)!=10 or z!=10:
                    yield 'prop',block(x-.18,x+.18,0,3.75,z-.18,z+.18)
    for j in range(20):
        z = -1-j
        h = 1+j*.4
        for i in range(-5,5):
            x = i*4.8
            yield 'seat',block(x+.2,x+4.6,0,h,z,z+.95)
            for k in range(5):
                yield 'mat',block(x+.42+k*.8,x+1.18+k*.8,h,h+.12,z+.12,z+.86)
    for z in range(-20,21,4):
        yield from wedged_bent(26,z,0,18)
        for x in (-26,26):
            yield from mitesaki(x,18,z,1 if z>=0 else -1)
    for s in (-1,1):
        for x in range(-24,25,4):
            yield 'pillar',block(x-.25,x+.25,0,18,s*21-.25,s*21+.25)
            yield from mitesaki(x,18,s*21,s)
        for i in range(104):
            x = i*.5-26
            yield ('curtain' if i%3 else 'night'),block(x,x+.49,9,18,s*21.4-.08,s*21.4+.08)
        yield 'plate',block(-27,27,19.8,20.2,s*21-.25,s*21+.25)
    yield from sori(31,26,10,5,19.6,15)
    for x in range(-20,21,4):
        yield 'loft',block(x-.2,x+.2,17.61,18.11,-20,20)
        for z in range(-15,16,3):
            yield 'attic',block(x-.18,x+.18,18.11,24.2,z-.18,z+.18)
    for z in range(-15,16,3):
        yield 'binder',block(-21,21,24.2,24.6,z-.22,z+.22)
    for x in (-15,0,15):
        yield from place(gable(9 if not x else 6,24.6,9 if not x else 5),x,0)
