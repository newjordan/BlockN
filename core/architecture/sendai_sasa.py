"""Seven winds of Sendai: imagined Tanabata festival palace, Y up, metres."""
from math import pi, sin, cos
import numpy as np
import trimesh
from .garan import place
from .kigumi import block, sori, wedged_bent, tokyo
from .woolhall import cut_stock


def fork():
    """Open saddle; opposed sliding wedges close the square journal box."""
    x = [-.4,-.29,.29,.4]
    z = [-.65,-.25,.25,.65]
    yield 'fork',cut_stock(x,[-.65,-.25,.25,.55,.75],z,
                           lambda i,j,k: j==0 or k!=1 and (j!=2 or i!=1))
    for top in (False,True):
        m = cut_stock(x[1:3],[.25,.55],[-.86,*z,.86],lambda *a: True)
        v = m.vertices
        mask = v[:,1]==(.25 if top else .55)
        v[mask,1] = .4+.13*v[mask,2]
        yield 'cap' if top else 'key',m


def journal(start):
    m = trimesh.creation.cylinder(radius=.25,height=.55-start,sections=32)
    m.vertices[:] = m.vertices[:,[2,0,1]]
    yield 'axle',m.apply_translation([(start+.55)/2,0,0])


def carrier():
    for s in (-1,1):
        yield 'yoke',block(4*s-.25,4*s+.25,-.3,.3,-4.25,4.25)
        yield from place(journal(-1.75),6*s,0,1-s)
        yield from place(fork(),0,4*s,2-s)
        for a,b in [(-3.75,-.65),(.65,3.75)]:
            yield 'yoke',block(a,b,-.3,.3,4*s-.25,4*s+.25)


def streamers():
    for s in (-1,1):
        yield from place(journal(-1.25),0,4*s,2-s)
        yield 'rim',block(-2.75,2.75,-.28,.28,2.5*s-.25,2.5*s+.25)
        yield 'rim',block(2.5*s-.25,2.5*s+.25,-.28,.28,-2.25,2.25)
    yield 'hub',block(-2.25,2.25,-.18,.18,-.18,.18)
    yield 'pole',block(-.16,.16,.18,2,-.16,.16)
    yield 'sun',trimesh.creation.icosphere(subdivisions=2,radius=2.35).apply_translation([0,3.5,0])
    for side in range(4):
        for i in range(12):
            x = (i-5.5)*.4
            length = 11+1.4*cos(i*2*pi/6)
            for j in range(16):
                m = block(x-.18,x+.18,-.28-length*(j+1)/16,-.28-length*j/16,2.48,2.52)
                y = m.vertices[:,1]+.28
                m.vertices[:,2] += .025*y*np.sin(.6*y+i)
                yield from place([('gold' if j in (2,13) else ('rose','jade','ivory','blue')[(side+i//3)%4],m)],0,0,side)


def swing(stock,axis,angle):
    transform = trimesh.transformations.rotation_matrix(angle,axis)
    for role,m in stock:
        yield role,m.apply_transform(transform)


def gimbal(roll,pitch):
    for s in (-1,1):
        yield from place(fork(),6*s,0,1-s)
    yield from swing(carrier(),[1,0,0],roll)
    yield from swing(swing(streamers(),[0,0,1],pitch),[1,0,0],roll)


def tower(n):
    h = 17+5*n
    for x in range(-9,10,3):
        for z in range(-9,10,3):
            yield 'ishi',block(x-.6,x+.6,0,.5,z-.6,z+.6)
            yield 'pile',block(x-.24,x+.24,.5,1.45,z-.24,z+.24)
        yield 'sill',block(x-.28,x+.28,1.45,1.8,-10,10)
    for i in range(-50,50):
        yield 'board',block(-10,10,1.8,2,i/5,(i+1)/5)
    for s in (-1,1):
        yield 'mast',block(6*s-.4,6*s+.4,2,h-.65,-.65,.65)
    for level in range(n+1):
        y = 2+5*level
        for z in range(-9,10,3):
            # Leave the moving curtain well free of transverse ties.
            if abs(z)>=6:
                yield from wedged_bent(9,z,y,y+5)
            else:
                for s in (-1,1):
                    yield 'hashira',block(9*s-.2,9*s+.2,y,y+5,z-.2,z+.2)
            for s in (-1,1):
                yield from place(tokyo(z,y+5,-9*s,-s),0,0,1)
        for side in range(4):
            def gallery():
                yield 'rail',block(-9,9,y,y+.22,9.1,9.4)
                for x in (() if side%2 else (-6,-3,0,3,6)):
                    yield 'post',block(x-.16,x+.16,y,y+5,8.82,9.18)
                    yield from tokyo(x,y+5,9,1)
                yield 'jade',block(-9,9,y+4,y+4.3,9.2,9.4)
                for i in range(-45,45):
                    if abs(i)>9:
                        yield 'gold',block(i/5,i/5+.08,y,y+4,9.23,9.37)
            yield from place(gallery(),0,0,side)
        for s in (-1,1):
            yield "brace",block(6*s-.22,6*s+.22,y+3.6,y+4,-9,9)
        yield from sori(11,11,3.7,2,y+5.7,11)
    for role,m in gimbal(.06*cos(n),.085*sin(n+1)):
        yield role,m.apply_translation([0,h,0])


def members():
    yield 'court',block(-38,38,-.5,0,-38,38)
    yield from tower(3)
    for i in range(6):
        a = pi*i/3
        yield from place(tower(1+i%2),27*cos(a),27*sin(a))
