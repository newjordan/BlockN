"""Yukidō: twin snow walks to a hilltop taiko sanmon. Metres, Y up."""
from math import sin, cos, pi
from . import sanmon
from .kigumi import block
from .uto import bored
from .bonsho import rod


PITCH = 8/18


def rake(mesh):
    mesh.vertices[:,1] += PITCH*mesh.vertices[:,0]
    return mesh


def roof_frame():
    # Cut on the level then shear both mating surfaces together. The continuous
    # ridge slides uphill through six closed mortises before rafters go on.
    yield 'spine',rake(block(-.15,18.15,4.68,4.92,-.12,.12))
    for i in range(6):
        x = 1.5+3*i
        yield 'collar',rake(block(x-.18,x+.18,3,3.36,-2.1,2.1))
        boss = bored(-.11,.11,-.48,.07,-.18,.18,0)
        boss.vertices[:] = boss.vertices[:,[2,1,0]]*[-1,3,3]+[x,4.8,0]
        yield 'king',rake(boss)
        for s in (-1,1):
            a,b = sorted((s*.33,s*1.33))
            brace = block(x-.11,x+.11,3.36,3.58,a,b)
            brace.vertices[:,1] += 1.33-s*brace.vertices[:,2]
            yield 'brace',rake(brace)
    for z in (-1.8,1.8):
        yield 'plate',rake(block(0,18,3.36,3.66,z-.14,z+.14))


def flight(base):
    yield from roof_frame()
    for i in range(6):
        x = 1.5+3*i
        yield "sleeper",rake(block(x-.17,x+.17,-.62,-.44,-1.62,1.62))
    for s in (-1,1):
        z = 1.8*s
        for i in range(6):
            x = 1.5+3*i
            yield 'foot',block(x-.43,x+.43,-base-1,-base-.65,z-.43,z+.43)
            post = block(x-.18,x+.18,-base-.65,3+x*PITCH,z-.18,z+.18)
            v = post.vertices
            v[v[:,1]>0,1] += (v[v[:,1]>0,0]-x)*PITCH
            yield 'standard',post
        for i in range(5):
            a = 1.68+3*i
            for h in range(-base,1,3):
                yield 'girt',block(a,a+2.64,h,h+.25,z-.1,z+.1)
            for h in (.35,1.18):
                yield 'rail',rake(block(a,a+2.64,h,h+.12,z-.09,z+.09))
            for j in range(11):
                u = a+.12+j*.24
                yield 'picket',rake(block(u-.036,u+.036,.47,1.18,z-.04,z+.04))
        yield 'string',rake(block(0,18,-.44,-.1,1.41*s-.18,1.41*s+.18))
        for i in range(40):
            x = .45*i
            # Crown at 5.01 falls 0.75 per metre to the eave plates.
            for j in range(11):
                a,b = sorted((s*j*.24,s*(j+1)*.24))
                tile = block(x,x+.45,5.17,5.29,a,b)
                tile.vertices[:,1] -= .75*s*tile.vertices[:,2]
                yield 'snow',rake(tile)
            a,b = sorted((s*.33 if abs(x+.225-(1.5+3*round((x+.225-1.5)/3)))<.25 else 0,s*2.64))
            beam = block(x+.16,x+.29,5.01,5.17,a,b)
            beam.vertices[:,1] -= .75*s*beam.vertices[:,2]
            yield 'rafter',rake(beam)
    for i in range(40):
        step = block(.45*i,.45*(i+1),.2*i-.1,.2*(i+1),-1.6,1.6)
        v = step.vertices
        v[(v[:,1]<.2*i)&(v[:,0]>.45*i),1] += .2
        yield 'step',step


def landing(a,z,h):
    for x in (a+.4,a+2.6):
        for u in (z-1.6,z+3,z+7.6):
            yield 'pier',block(x-.22,x+.22,-1,h-.4,u-.22,u+.22)
        yield 'bearer',block(x-.2,x+.2,h-.4,h-.12,z-2,z+8)
    for i in range(25):
        yield 'board',block(a,a+3,h-.12,h,z-2+i*.4,z-2+(i+1)*.4)
    edge = a+.2 if a==1 else a+2.8
    for i in range(21):
        u = z-1.9+i*.49
        yield 'picket',block(edge-.06,edge+.06,h,h+1,u-.06,u+.06)
    yield 'rail',block(edge-.1,edge+.1,h+1,h+1.15,z-2,z+8)


def ascent():
    for k in range(4):
        z = -18+6*k
        for role,m in flight(8*k):
            if k%2:
                m.vertices[:,[0,2]] *= -1
            yield role,m.apply_translation([22 if k%2 else 4,8*k,z])
        if k<3:
            yield from landing(1 if k%2 else 22,z,8*(k+1))


def taiko():
    for x in (-1,1):
        yield 'cradle',block(x-.14,x+.14,9.62,10.82,-.94,.94)
    yield 'shell',rod([0,12.32,-.9],[0,12.32,.9],1.8)
    for s in (-1,1):
        yield 'hide',rod([0,12.32,.9*s],[0,12.32,.98*s],1.8)
        for i in range(48):
            x,y = 1.69*cos(i*pi/24),12.32+1.69*sin(i*pi/24)
            yield 'stud',rod([x,y,.98*s],[x,y,1.04*s],.047)


def members():
    yield 'ground',block(-27,27,-1.5,-1,-22,24)
    yield 'rock',block(-16,16,-1,32,3,22)
    yield 'rock',block(-4,4,-1,32,-2,3)
    for s in (-1,1):
        for role,m in ascent():
            if s<0:
                m.vertices[:,0] *= -1
                m.invert()
            yield role,m
        yield 'approach',block(1 if s>0 else -4,4 if s>0 else -1,-1,0,-20,-16)
    for source in (sanmon.members(),taiko()):
        for role,m in source:
            yield role,m.apply_translation([0,32,13])
