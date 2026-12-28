"""Hida mountain incline study. Three cable roads linked by lateral transfer tables."""
import numpy as np
from .bonsho import rod
from trimesh.geometry import align_vectors
from .garan import slope
from .kigumi import block
from .woolhall import cut_stock


def chair():
    # Two jaws capture the foot of a continuous T rail. Drive the headed
    # tie from the valley side, then drop the retaining pin behind the jaw.
    for s in (-1,1):
        jaw = cut_stock([-.24,-.08,.08,.24],[0,.08,.2,.28,.38,.48],
                        [0,.08,.18,.36],lambda i,j,k:
                        not (j==1 and i==1 or j==3 and k<2 or j==4 and k==0))
        if s<0:
            jaw.apply_scale([1,1,-1])
        yield 'jaw',jaw
    yield 'tie',cut_stock([-.14,-.08,-.04,.04,.08,.14],[.04,.08,.2,.24],
                          [-.48,-.36,.36,.44,.5],lambda i,j,k:
                          k==0 or j==1 and 1<=i<=3 and (i,k)!=(2,2))
    yield 'pin',block(-.04,.04,.01,.29,.36,.44)


def timber(a,b,r):
    delta = np.subtract(b,a)
    length = np.linalg.norm(delta)
    mat = align_vectors([1,0,0],delta/length)
    mat[:3,3] = a
    return block(0,length,-r,r,-r,r).apply_transform(mat)


def bent(x,y,z):
    levels = int(y//4)
    for s in (-1,1):
        w = z+3*s
        yield 'ishi',block(x-.63,x+.63,0,.6,w-.63,w+.63)
        yield 'mast',block(x-.33,x+.33,.6,y-.5,w-.33,w+.33)
        for a,b in zip(np.linspace(.6,y-.5,levels+1),np.linspace(.6,y-.5,levels+1)[1:]):
            yield 'brace',timber([x+s*.47,a,z-3*s],[x+s*.47,b,z+3*s],.14)
            yield 'red',block(x+s*.42-.09,x+s*.42+.09,a,a+.24,z-3.55,z+3.55)
    yield 'cap',block(x-.4,x+.4,y-.5,y,z-4,z+4)


def incline(base):
    def grade(x,z):
        return x/6+14+base
    for x in range(-36,37,4):
        yield from bent(x,grade(x,0),0)
        if x==36:
            continue
        for side in (-1,1):
            for i in range(int(grade(x,0)//4)):
                a = 1+i*4
                yield 'web',timber([x,a,3.46*side],[x+4,a+3,3.46*side],.13)
                yield 'web',timber([x,a+3,3.72*side],[x+4,a,3.72*side],.13)
    for z in (-3,-1,1,3):
        yield slope('beam',-36,36,z-.28,z+.28,grade,.54)
    for i in range(288):
        x = -36+i*.25
        yield slope('board',x,x+.246,-3.65,3.65,lambda u,v:grade(u,v)+.54,.16)
        if i%4==0:
            for s in (-1,1):
                yield slope('railpost',x,x+.14,s*3.5-.07,s*3.5+.07,lambda u,v:grade(u,v)+.7,1.3)
    for s in (-1,1):
        for h in (1.2,2):
            yield slope('red',-36,36,s*3.5-.07,s*3.5+.07,lambda u,v:grade(u,v)+h,.12)
        for role,m in track():
            m.vertices[:,1] += grade(m.vertices[:,0],0)+.7
            yield role,m.apply_translation([0,0,s])
    yield 'rope',rod([-36,9.5+base,0],[36,21.5+base,0],.045)


def track():
    for x in np.arange(-35.5,36):
        for role,m in chair():
            yield role,m.apply_translation([x,0,0])
    yield 'foot',block(-36,36,.28,.38,-.18,.18)
    yield 'iron',block(-36,36,.38,.59,-.08,.08)


def station():
    # Local coordinates: incoming track ends at (0,0,0); outbound starts at z=14.
    for x in (1,6,11):
        for z in (-3,7,18):
            yield 'column',block(x-.35,x+.35,-20,.18,z-.35,z+.35)
            if z!=7:
                yield 'upright',block(x-.35,x+.35,.4,9,z-.35,z+.35)
        yield 'sill',block(x-.36,x+.36,-.3,.18,-4,20)
        yield 'girder',block(x-.4,x+.4,9,9.5,-4,19)
        for z in (-3,18):
            s = 1 if z<0 else -1
            yield 'knee',timber([x,6,z],[x,9,z+3*s],.19)
    for z in range(-3,19,3):
        yield 'tiebeam',block(0,12,9.5,9.9,z-.18,z+.18)
        for x in (1,6,11):
            yield 'king',block(x-.16,x+.16,9.9,13.68-.56*abs(x-6)+.018*(z-8)**2,z-.16,z+.16)
    for i in range(96):
        z = -4+i*.25
        yield 'deck',block(0,12,.18,.4,z,z+.248)
    for x in (2,7):
        yield 'iron',block(x-.09,x+.09,.4,.54,-2,16)
    for i in range(36):
        yield 'table',block(i*.25,i*.25+.248,.54,.7,-1.85,1.85)
    for s in (-1,1):
        yield 'iron',block(0,9,.7,1.29,s-.08,s+.08)
    yield 'axle',rod([10,2.5,-2],[10,2.5,2],.25)
    for s in (-1,1):
        yield 'drum',rod([10,2.5,s],[10,2.5,s*1.18],1.48)
        yield 'stand',block(9.6,10.4,.4,2.5,1.6*s-.22,1.6*s+.22)
    for z in np.linspace(-.95,.95,20):
        yield 'coil',rod([10,2.5,z-.048],[10,2.5,z+.048],1)
    yield 'rope',rod([0,1.5,0],[10,1.5,0],.045)
    for s in (-1,1):
        def roof(x,z):
            return 14-.56*s*(x-6)+.018*(z-8)**2
        for z in np.linspace(-5,21,53):
            yield slope('rafter',*sorted((6,6+s*8)),z-.1,z+.1,lambda x,z:roof(x,z)-.32,.32)
        for i in range(20):
            for j in range(104):
                z = -5+j*.25
                yield slope('kawara',*sorted((6+s*i*.4,6+s*(i+1)*.4)),z,z+.247,roof,.11)
    for j in range(52):
        z = -5+j*.5
        yield slope('ridge',5.78,6.22,z,z+.5,lambda x,z:14+.018*(z-8)**2,.42)


def members():
    for n in range(3):
        s = (-1)**n
        for source,origin in [(incline(12*n),[0,0,14*n-14]),
                              (station(),[36*s,20+12*n,14*n-14])]:
            for role,m in source:
                if role=='column':
                    m.vertices[m.vertices[:,1]<0,1] -= 12*n
                if s<0:
                    m.apply_scale([-1,1,1])
                yield role,m.apply_translation(origin)
