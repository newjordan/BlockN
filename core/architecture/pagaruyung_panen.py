"""Panen: imagined Minangkabau harvest theatre ringed by rangkiang. Y up, metres."""
from math import sin, cos, pi
import numpy as np
from .garan import place, slope
from .hida import timber
from .kigumi import block
from .woolhall import cut_stock


def bent(pitch=.1):
    """One palmwood outrigger trapped against both faces of each pierced stilt."""
    xs = [-.3,-.16,.16,.3]
    for z in (-3,3):
        yield 'stilt',cut_stock([-.58,*xs,.58],[.5,6,6.8,14],[z-.6,z+.6],
                               lambda i,j,k: j!=1 or i in (0,4))
    zs = [-5]
    for z in (-3,3):
        zs.extend([z-.88,z-.6,z+.6,z+.88])
    beam = cut_stock(xs,[6,6.8],zs+[5],lambda i,j,k: i!=1 or k%2==0)
    def wedge(m):
        _,y,z = m.vertices.T
        mask = np.isclose(abs(abs(z)-3),.88)
        z[mask] += np.sign(z[mask]-np.round(z[mask]/3)*3)*pitch*(y[mask]-6.4)
        return m
    yield 'outrigger',wedge(beam)
    for z in (-3,3):
        for s in (-1,1):
            a,b = sorted([z+s*.6,z+s*.88])
            yield 'cotter',wedge(block(-.16,.16,5.45,7.12,a,b))


def roof(x,z):
    return 15+(6+11*(abs(x)/7)**4)*(1-abs(z)/6)**1.6


def tower():
    for j in range(-10,10):
        for a,b in [(-5,-4.18),(-3.82,3.82),(4.18,5)]:
            yield 'floor',block(a,b,6.8,7.14,j*.5,j*.5+.5)
    for s in (-1,1):
        yield from place(bent(),4*s,0)
        for z in (-3,3):
            x = s*4
            yield 'pad',block(x-.9,x+.9,0,.5,z-.9,z+.9)
            yield 'knee',timber((x,3,z),(x,6,1*s+z),.27)
        yield 'plate',block(-5,5,14,14.55,s*3-.33,s*3+.33)
        for j in range(-10,10):
            if abs(j+.5)<4:
                yield 'bin',block(j*.5,j*.5+.5,7.14,8.4,s*2-.65,s*2+.65)
                yield 'rice',block(j*.5,j*.5+.5,8.4,8.52,s*2-.55,s*2+.55)
        for i in range(12):
            a,b = sorted([s*i/2,s*(i+1)/2])
            for j in range(-28,28):
                role,m = slope(('palm','reed','char')[(i//4+j*j)%3],j/4,j/4+.25,a,b,roof,.29)
                x,y,z = m.vertices.T
                x += 4*(x/7)**5*(1-abs(z)/6)
                yield role,m
            for j in range(-5,6):
                yield slope('spar',j-.1,j+.1,a,b,lambda x,z:roof(x,z)-.26,.26)
        for j in range(-5,6):
            yield 'prop',timber((j,14.55,3*s),(j,roof(j,0)-.2,0),.18)
        for j in range(12):
            t = j/4
            yield 'gold' if j%2 else 'red',timber((s*(11+t*.5),32+t,0),
                                                    (s*(11.125+t*.5),32.25+t,0),.22)
        for j in range(-19,19):
            for k in range(8):
                m = block(-.11,.11,k/8,(k+1)/8,j/4,j/4+.25)
                u,v,w = m.vertices.T
                u += s*(5.77+v*(1-abs(w)/6))
                v[:] = 14.14+v*(roof(5.8,w)-14.14)
                yield ('char','red','gold','red','char')[(k+int(abs(j+.5)))%5],m
        # Sloping woven wall panels, interrupted by a high loading aperture.
        for axis,n in [(0,8),(2,10)]:
            for j in range(-n,n):
                for k in range(14):
                    if axis==2 and s<0 and -2<=j<2 and k<7:
                        continue
                    m = block(j/2,j/2+.5,7.14+k/2,7.64+k/2,-.09,.09)
                    u,y,v = m.vertices.T
                    v += s*((9-n/2)+.11*(y-7.14))
                    u *= 1+.021*(y-7.14)
                    if axis==0:
                        m.vertices[:,[0,2]] = m.vertices[:,[2,0]]*[-1,1]
                    yield ('red','gold','red','char','ivory','char','red','char')[(int(abs(j+.5))+abs(k-7))%8],m
        yield 'rail',timber((s*.73,0,-9),(s*.73,7.14,-5),.13)
    for j in range(24):
        yield 'rung',block(-.85,.85,7.14*(j+1)/24-.1,7.14*(j+1)/24,-9+j/6,-9+(j+1)/6)


def members():
    yield 'court',block(-67,67,-.6,0,-67,67)
    for i in range(12):
        a = i*pi/6
        scale = 1.3 if i%3==0 else 1
        for r,m in tower():
            x,y,z = m.vertices.T
            x[:],z[:] = (x*cos(a)+(z+51/scale)*sin(a))*scale, ((z+51/scale)*cos(a)-x*sin(a))*scale
            y *= scale
            yield r,m
    for i in range(144):
        a = i*pi/72
        for j in range(9):
            m = block(0,1,0,.6+j*.34,19+j*1.6,20.6+j*1.6)
            x,y,z = m.vertices.T
            t = a+x*pi/72
            x[:],z[:] = z*np.sin(t),z*np.cos(t)
            if j==0 or i%12 not in (0,11):
                yield 'bench' if j else 'red',m
    for j in range(-38,38):
        w = (19**2-((j+.5)/2)**2)**.5
        yield 'floor',block(-w,w,0,.6,j/2,j/2+.5)
