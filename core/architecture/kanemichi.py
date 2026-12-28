"""Kanemichi — a hundred-metre bell haul beside a 300-step sanmon ascent."""
from . import bonsho, imoji, sanmon, torodo
from .garan import place
from .kigumi import block
from .uto import bored


def brake():
    # Crossbar bridges both racks. Twin straps pendant from the deck trap it.
    for role,a,b in [('strap',-.65,-.3),('brake',-.3,.3),('strap',.3,.65)]:
        w,h = (3.45,.32) if role=='brake' else (.6,.7)
        m = bored(-w/3,w/3,-.32/3,h/3,a,b,0)
        yield role,m.apply_scale([3,3,1]).apply_translation([0,.48,0])
    yield 'cotter',block(-.12,.12,.36,.6,-.94,.94)


def sled():
    yield from brake()
    for x in (-2,2):
        yield 'runner',block(x-.25,x+.25,.8,1.18,-1,6)
    for j in range(28):
        z = j*.25-1
        yield 'raft',block(-2.5,2.5,1.18,1.43,z,z+.25)
    for role,m in bonsho.casting():
        if role not in ('neck','saddle'):
            yield role,m.apply_translation([0,-1.02,2.6])
    # Octagonal chock ring tangent to the rolled mouth.
    from math import pi, tan
    from trimesh.transformations import rotation_matrix
    for j in range(8):
        m = block(1.92,2.21,1.43,1.68,-1,1)
        m.vertices[:,2] *= m.vertices[:,0]*tan(pi/8)
        yield 'chock',m.apply_transform(rotation_matrix(j*pi/4,[0,1,0])).apply_translation([0,0,2.6])


def haul(index):
    if index not in range(1,47):
        raise ValueError('outside rack')
    for s in (-1,1):
        x = s*2
        yield 'sleeper',block(x-.42,x+.42,-.3,0,0,100)
        yield 'track',block(x-.32,x+.32,0,.8,0,100)
        x = s*3
        yield 'rack',block(x-.35,x+.35,-.3,0,0,100)
        for j in range(1,51):
            yield 'stop',block(x-.35,x+.35,0,.72,j*2-.9,j*2-.3)
    for role,m in sled():
        yield role,m.apply_translation([0,0,2*index])


def ascent():
    for i in range(300):
        z,h = i*4/15,i/5
        step = block(-5,5,h-.35,h+.2,z,z+4/15)
        v = step.vertices
        low = v[:,1]<h
        v[low,1] += .75*(v[low,2]-z)
        yield 'tread',step
    for j in range(50):
        z,h = j*1.6,j*1.2
        rock = block(-14,14,-6,h-4,z,z+1.6)
        v = rock.vertices
        high = v[:,1]>-6
        v[high,1] += .75*(v[high,2]-z)
        yield 'ishi',rock
        for s in (-1,1):
            x = s*4.8
            yield 'newel',block(x-.1,x+.1,h+.2,h+1.4,z,z+.2)
            rail = block(x-.09,x+.09,h+1.25,h+1.4,z,z+1.6)
            rail.vertices[:,1] += .75*(rail.vertices[:,2]-z)
            yield 'rail',rail
    for x,index in [(-9,15),(9,32)]:
        for role,m in haul(index):
            m.vertices[:,1:] = m.vertices[:,1:] @ [[.8,-.6],[.6,.8]]
            yield role,m.apply_translation([x,0,0])
    for a,b in [(-14,-5),(-5,5),(5,14)]:
        m = block(a,b,-4,0,0,80)
        v = m.vertices
        v[:,1] += .75*v[:,2]-(v[:,1]==0)*(.35 if a==-5 else .375)
        yield 'bed',m


def beacon():
    yield from imoji.tower()
    for i,w in enumerate((8,7,6)):
        for side in range(4):
            beam = block(-w,w,10*i+8.2,10*i+8.42,-w-.93,-w+.27)
            yield from place([('lightbar',beam)],0,0,side)
            for j in range(-w+1,w):
                for role,m in place(torodo.lantern(j,-w-.8,7.6-(j%3)*.35),0,0,side):
                    m.vertices[:,1] += 10*i-3.3
                    yield role,m


def members():
    yield from ascent()
    for j in range(16):
        w = 46-j*.4
        yield 'ishi',block(-w,w,4*j-4,4*j,80,112)
    for x in (-28,0,28):
        for role,m in place(beacon() if x else sanmon.members(),x,96):
            yield role,m.apply_translation([0,60,0])
