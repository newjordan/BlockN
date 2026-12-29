"""Neringa · imagined Lithuanian lagoon festival cathedral. Y up, metres.
Seven billowing shingle sails, with octagonal partners on paired bridge beams.
"""
from math import pi, sin, cos
import numpy as np
import trimesh
from .kigumi import block, solid, _U, _V, _W


def sector(start, count, inner, outer):
    # Sweep one four-corner radial section, capping only the two exposed ends.
    verts, faces = [], []
    for i in range(count+1):
        a = (start+i)*pi/4
        for r,y in ((inner[0],8),(inner[1],9),(outer[1],9),(outer[0],8)):
            verts.append((r*sin(a),y,r*cos(a)))
        if i<count:
            for k in range(4):
                p,q = i*4+k,i*4+(k+1)%4
                faces.extend([(p,q,q+4),(p,q+4,p+4)])
    n = count*4
    faces.extend([(0,2,1),(0,3,2),(n,n+1,n+2),(n,n+2,n+3)])
    return trimesh.Trimesh(verts,faces,process=False)


def partners(head):
    yield 'mast',trimesh.creation.cylinder(.6,height=head-.4,sections=8,
        segment=[[0,.4,0],[0,head,0]])
    for i in (0,4):
        yield 'partner',sector(i,4,(.72,.87),(1.7,1.7))
    for i in range(8):
        yield 'dog' if i%2 else 'wedge',sector(i,1,(.6,.6),(.72,.87))


def height(n,x,v):
    u = abs(x)/18
    return 10+8*(1-u*u)+(25-5*abs(n))*(1-u)**2*(1-v*v)**2


def sail(n,x0,x1,v0,v1,d,h):
    x,v = x0+(x1-x0)*_U,v0+(v1-v0)*_W
    return solid(np.column_stack((x,height(n,x,v)+d+h*_V,7*v)))


def bay(n):
    yield 'ishi',block(-1,1,0,.4,-1,1)
    yield from partners(height(n,0,0)-1.7)
    for j in range(-30,30):
        v = (j+_W)/30
        y = height(n,0,v)-1.7+.9*_V
        yield "keel",solid(np.column_stack((.48*_U-.24,y,7*v)))
    for s in (-1,1):
        z = s*1.14
        yield 'bridge',block(-8,8,7.3,8,z-.22,z+.22)
        for x in (-7,7):
            yield 'ishi',block(x-.6,x+.6,0,.4,z-.6,z+.6)
            yield 'pier',block(x-.32,x+.32,.4,7.3,z-.32,z+.32)
    for i in range(-48,48):
        x = i*.375
        for j in range(-30,30):
            a,b = abs(i+ .5)%16,abs(j+.5)%20
            diamond = abs(a-8)+abs(b-10)
            role = ('flax' if 6<diamond<8 else 'red' if diamond<4 else
                    'sea' if (i+j)%3 else 'foam')
            yield role,sail(n,x,x+.375,j/30,(j+1)/30,0,.12)
        for j in range(-4,5):
            yield 'rib',sail(n,x,x+.375,j*.235-.019,j*.235+.019,-.8,.58)
        if i%4==0:
            for j in range(-30,30):
                yield 'purlin',sail(n,x,x+.18,j/30,(j+1)/30,-.22,.22)
    for s in (-1,1):
        x = 17*s
        for j in range(-4,5):
            z = 7*j*.235
            yield 'post',block(x-.17,x+.17,0,height(n,x,j*.235)-.8,z-.13,z+.13)
        for j in range(56):
            z = j*.25-7
            y = 3.4+.65*cos(z*pi/1.645)
            yield 'stave',block(x-.07,x+.07,0,y,z,z+.24)
            yield 'red',block(x-.08,x+.08,y,y+.18,z,z+.24)
            yield 'flax',block(x-.06,x+.06,y+.18,8.9,z,z+.065)
        for j in range(-6,6):
            z = j*1.07+.53
            for c in (4,11):
                x = s*c
                for u in (-1,1):
                    yield 'leg',block(x+u*1.5-.08,x+u*1.5+.08,0,.42,z-.18,z+.18)
                yield 'bench',block(x-1.9,x+1.9,.42,.5,z-.22,z+.22)
                yield 'back',block(x-1.9,x+1.9,.5,1,z-.22,z-.14)
    # Painted pierced wind vane above the ridge.
    y = height(n,0,0)+.12
    yield 'spire',block(-.12,.12,y,y+4,-.12,.12)
    for j in range(16):
        yield 'red' if j%2 else 'flax',block(.12+j*.2,.32+j*.2,y+2,y+3.7-j%4*.34,-.06,.06)


def members():
    yield 'water',block(-36,36,-2,-1.8,-63,63)
    for i in range(-5,6):
        for j in range(-13,14):
            yield 'pile',block(i*4-.3,i*4+.3,-1.8,-.4,j*4-.3,j*4+.3)
    for i in range(-88,88):
        yield 'board',block(i*.25,i*.25+.25,-.4,0,-54,54)
    for n in range(-3,4):
        for role,m in bay(n):
            yield role,m.apply_translation([0,0,14*n])
