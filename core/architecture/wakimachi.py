"""Wakimachi indigo exchange. Fantastical vertical udatsu street, metres Y up."""
from math import sin, cos, pi
import trimesh
from .garan import place, slope
from .kanda import bored
from .kigumi import block
from .woolhall import cut_stock


def yaw(m,a):
    return m.apply_transform(trimesh.transformations.rotation_matrix(-a,[0,1,0]))


def eye(left,right,y):
    return bored(left*2,right*2,.32,0,.28).apply_scale(.5).apply_transform(
        trimesh.transformations.rotation_matrix(-pi/2,[1,0,0])).apply_translation([0,y,0])


def spindle(lo,hi):
    return trimesh.creation.cylinder(.08,hi-lo,sections=32).apply_transform(
        trimesh.transformations.rotation_matrix(-pi/2,[1,0,0])).apply_translation([0,(lo+hi)/2,0])


def taper(m):
    for p in m.vertices:
        if abs(p[1]-.41)<1e-8:
            p[1] += .1*(p[2]+.6)
    return m


def box(a):
    # Twin blind-side cheeks pass right through the jamb. Drive from the street.
    jamb = cut_stock([-.24,-.16,.16,.24],[-.53,-.29,-.15,.15,.29,.41,.53],
                     [-.82,-.38],lambda i,j,k:i!=1 or j not in (1,3,4))
    yield 'jamb',taper(jamb)
    for y in (-.22,.22):
        yield 'cheek',yaw(eye(-.94,.16,y),pi/2)
    yield 'kusabi',taper(block(-.16,.16,.29,.41,-.99,-.24))
    yield 'strap',yaw(eye(-.16,.32,0),a)
    yield 'pintle',spindle(-.36,.36)


def shutter(a):
    for y in (-1,1):
        for role,m in box(a):
            yield role,m.apply_translation([0,y,0])
    for lo,hi in [(-2,-1.53),(-.47,.47),(1.53,2)]:
        yield 'post',block(-.24,.24,lo,hi,-.82,-.38)
    for leaf in (0,1):
        # Equal leaf lengths keep the closing stile on the facade datum.
        def pose(m):
            return yaw(m,-a if leaf else a).apply_translation([leaf*2*cos(a),0,leaf*2*sin(a)])
        for x in (.38,1.62):
            yield 'stile',pose(block(x-.06,x+.06,-1.4,1.4,-.07,.07))
        for j in range(13):
            x = .5+j/12
            yield 'renji',pose(block(x-.019,x+.019,-1.28,1.28,.01,.056))
        for y in (-1.34,-.66,0,.66,1.34):
            yield 'rail',pose(block(.44,1.56,y-.06,y+.06,-.065,.01))
        for y in (-1,1):
            if leaf:
                yield 'knuckle',pose(eye(-.16,.32,y+.09))
                yield 'catch',pose(eye(-.32,.16,y).apply_translation([2,0,0]))
            else:
                yield 'knuckle',pose(eye(-.32,.16,y-.09).apply_translation([2,0,0]))
                yield 'hinge',pose(spindle(y-.21,y+.21).apply_translation([2,0,0]))
    yield 'handle',spindle(-1.34,1.34).apply_translation([4*cos(a),0,0])


def mansion(n):
    h = 5*n
    for j in range(n):
        y = j*5
        for x in range(-10,11,5):
            for z in (-8,-4,0,4):
                yield 'pillar',block(x-.2,x+.2,y,y+5,z-.2,z+.2)
            yield 'tie',block(x-.16,x+.16,y+4.63,y+5,-8.5,9.6)
        for i in range(80):
            x = i*.25-10
            yield 'board',block(x,x+.25,y,y+.2,-8.2,8.2 if j==0 or x<3 or x>=5 else 1)
            yield 'back',block(x,x+.245,y+.2,y+5,-8.3,-8.2)
        if j<n-1:
            for i in range(25):
                z = 1+i*.28
                yield 'tread',block(3.05,4.77,y+.28+.2*i,y+.4+.2*i,z,z+.28)
            for x in (3.22,4.6):
                yield slope('string',x-.08,x+.08,1,8,lambda x,z:y-.1+(z-1)*5/7,.38)
        for b in range(4):
            x = b*5-10
            a = .19+.22*((b+j+n)%5)
            for role,m in shutter(a):
                yield role,m.apply_translation([x+.45,y+2.5,8.5])
            for lo,hi in [(.2,.5),(4.5,4.75)]:
                yield 'sill',block(x,x+5,y+lo,y+hi,7.6,8.3)
            yield 'plaster',block(x+4.6,x+5,y+.5,y+4.5,7.65,7.75)
            if not j:
                for k in range(5):
                    u = x+.3+k*.89
                    yield 'ai',block(u,u+.85,2.6+.1*(k%2),4.54,10.65,10.69)
                    yield 'crest',block(u+.31,u+.54,3.28,3.65,10.69,10.7)
        yield 'fascia',block(-10,10,y+4.55,y+4.75,10.46,10.72)
        for i in range(64):
            for k in range(8):
                yield slope('kawara',i*.3125-10,(i+1)*.3125-10,8+k*.35,8.35+k*.35,
                            lambda x,z:y+5.35-.25*(z-8),.11)
    for s in (-1,1):
        x = 10.25*s
        yield 'plaster',block(x-.25,x+.25,0,h+.6,-8.4,10.6)
        for k in range(40):
            z = k*.5-10
            top = h+5.2-.45*abs(z+.25)
            yield 'gable',block(x-.25,x+.25,h+.6,max(h+.61,top),z,z+.5)
            for d in (-1,1):
                u = x+min(d,0)*.66
                yield slope('cap',u,u+.66,z,z+.5,lambda a,b:(h+5.2-.45*abs(b))-.4*abs(a-x),.15)
        for i in range(80):
            u = i*.25-10
            for k in range(30):
                z = (k if s>0 else -k-1)/3
                yield slope('kawara',u,u+.25,z,z+1/3,lambda x,z:h+4.2-.45*abs(z),.15)
            yield slope('taruki',u,u+.12,min(0,s*10),max(0,s*10),lambda x,z:h+3.98-.45*abs(z),.22)
    yield 'ridge',block(-10,10,h+4.35,h+4.72,-.2,.2)
    for z in range(-8,9,2):
        level = h+3.68-.45*abs(z)
        yield 'purlin',block(-10,10,level,level+.3,z-.13,z+.13)
    for x in range(-10,11,5):
        for z in range(-8,9,2):
            yield 'queen',block(x-.14,x+.14,h,h+3.68-.45*abs(z),z-.14,z+.14)


def members():
    yield 'earth',block(-35,35,-.7,0,-12,15)
    for x,n in [(-22,3),(0,5),(22,4)]:
        yield from place(mansion(n),x,0)
