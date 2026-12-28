"""Awaji-inspired puppet opera. Invented butterfly journal boxes; metres, Y up."""
from math import pi, sin, cos, sqrt
import trimesh
from core.architectural_geometry import extrude_profile
from .kigumi import block, mitesaki, sori


def upright(profile, h, y):
    m = extrude_profile(profile,h)
    m.vertices[:] = m.vertices[:,[0,2,1]]*[1,-1,1]
    return m.apply_translation([0,y+h/2,0])


def bearing():
    arc = [(.31*cos(i*pi/24),.31*sin(i*pi/24)) for i in range(25)]
    slot = [(.61,0),(.54,.32),(.96,.32),(.89,0)]
    edge = [*reversed(slot),*arc,*[(-x,z) for x,z in slot]]
    for side,name in ((1,'back'),(-1,'front')):
        yield name,upright([(x,side*z) for x,z in [*edge,(-1.2,0),(-1.2,.65),(1.2,.65),(1.2,0)]],.6,0)
        yield 'butterfly',upright([(side*x,z) for x,z in slot+[(.96,-.32),(.54,-.32)]],.6,0)


def scenery(face,u,v):
    if (u-.68)**2+(v-.76)**2 < .014:
        return 'sun'
    if v < .22+.04*sin(23*u+face):
        return 'foam' if int(v*32+sin(22*u))%3==0 else 'sea'
    if v < .79-abs(u-.39)*1.16:
        return 'snow' if v>.6+.04*sin(33*u) else 'peak'
    return ("sky","dusk","dawn")[face]


def drum(angle=0):
    shaft = trimesh.creation.cylinder(radius=.30,height=10,sections=48)
    shaft.apply_transform(trimesh.transformations.rotation_matrix(pi/2,[1,0,0]))
    yield 'axle',shaft.apply_translation([0,5,0])
    a = 1.96*sqrt(3)
    for k in range(3):
        turn = trimesh.transformations.rotation_matrix(angle+k*2*pi/3,[0,1,0])
        for h in (.9,4.85,8.8):
            yield 'spoke',block(-.14,.14,h,h+.3,-1.84,-.265).apply_transform(turn)
            yield 'batten',block(-3.16,3.16,h,h+.3,-1.96,-1.84).apply_transform(turn)
        for i in range(30):
            x = a*(2*i/30-1)
            for j in range(36):
                m = block(x,x+2*a/30,.9+j*8.2/36,.9+(j+1)*8.2/36,-2.04,-1.96)
                yield scenery(k,(i+.5)/30,(j+.5)/36),m.apply_transform(turn)


def house():
    for i in range(144):
        yield 'board',block(-22,22,-.24,0,i/4-18,i/4-17.75)
    for x in range(-20,21,4):
        yield 'joist',block(x-.3,x+.3,-.84,-.24,-18,18)
        for z in range(-16,17,4):
            yield 'pile',block(x-.36,x+.36,-2,-.84,z-.36,z+.36)
    for n in range(12):
        z = -2-n
        for x in (-15,-4,7):
            yield 'box',block(x,x+8,0,.24*(n+1),z-1,z)
            for i in range(5):
                yield 'rail',block(x+2*i-.05,x+2*i+.05,.24*(n+1),.24*(n+2),z-1,z)
    for k in range(3):
        w,b,y = 20-4*k,16-4*k,12+5*k
        base = 0 if not k else y-5+.92
        for s in (-1,1):
            z = s*b
            for x in range(-w,w+1,4):
                yield 'pillar',block(x-.32,x+.32,base,y-1.8,z-.32,z+.32)
                yield from mitesaki(x,y-1.8,z,s)
            for x in range(-w,w):
                if not k and s<0 and abs(x+.5)<8:
                    yield 'curtain',block(x,x+1,7+sin(x)*.25,10,z-.1,z+.1)
                    continue
                yield 'paper',block(x,x+1,base,y-1.8,z-.08,z+.08)
                for j in range(4):
                    yield 'renji',block(x+j/4,x+j/4+.05,base,y-1.8,z-.12,z+.12)
            for j in range(-b,b):
                yield 'paper',block(s*w-.08,s*w+.08,base,y-1.8,j,j+1)
                if j%4==0 and j!=-b:
                    yield 'pillar',block(s*w-.32,s*w+.32,base,y,j-.3,j+.3)
            yield 'nuki',block(-w-1,w+1,y,y+.4,z-.3,z+.3)
        for x in range(-w,w+1,4):
            yield 'tie',block(x-.2,x+.2,y+.4,y+.92,-b,b)
            if k==2 and abs(x)<=4:
                yield 'king',block(x-.15,x+.15,y+.92,29,-.18,.18)
        yield from sori(w+3,b+3,10.95 if k==2 else 6.98,6 if k==2 else 3,y+1,rows=12)
    yield 'ridge',block(-5,5,29,29.6,-.28,.28)


def members():
    yield from house()
    for i in range(10):
        yield 'tread',block(-8,8,-2,-.2*i,-18.45-.45*i,-18-.45*i)
    for x in (-14,14):
        yield 'pillar',block(x-.4,x+.4,0,12.4,7.6,8.4)
    yield 'summer',block(-14,14,10,10.7,7.3,8.7)
    for i in range(3):
        x = (i-1)*8.4
        for y in (0,9.4):
            for role,m in bearing():
                yield role,m.apply_translation([x,y,8])
        for role,m in drum(i*2*pi/3):
            yield role,m.apply_translation([x,0,8])
