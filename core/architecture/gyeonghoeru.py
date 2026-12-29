"""Joseon banquet island study. Invented pinned lantern wells, metres Y up."""
from math import pi, tan
import numpy as np
import trimesh
from .woolhall import cut_stock
from .kigumi import block, sori, mitesaki


def ring(radius=2.9):
    """Fold a lap grid around eight arrises. Even rails drop onto odd rails.

    Each bore straddles the fold: map both sides on the neighbouring flats
    rather than extending the tangent, so even the bent pin seats exactly.
    """
    u = [-1.2,-1.06,-1,-.94,-.8,.8,.94,1,1.06,1.2]
    r = [radius-d for d in (.46,.31,.15,0)]
    for n in range(8):
        def fold(m):
            t,y,d = m.vertices.T.copy()
            face = np.sign(t)*(abs(t)>1)
            a = (n+face)*pi/4
            w = (t-2*face)*tan(pi/8)
            m.vertices[:] = np.column_stack((d*(w*np.cos(a)+np.sin(a)),y,
                                            d*(np.cos(a)-w*np.sin(a))))
            return m
        def wood(i,j,k):
            return (i==4 or j!=n%2) and not (i in (1,2,6,7) and k==1)
        yield ('jade','cinnabar')[n%2],fold(cut_stock(u,[0,.15,.3],r,wood))
        yield 'pin',fold(cut_stock(u[6:9],[0,.15,.3],r[1:3],lambda *p:True))


def well():
    for i in range(3):
        for role,m in ring(2.9-i*.36):
            yield role,m.apply_translation((0,i*.3,0))
    # Painted sunburst closes the throat.
    for i in range(64):
        a,b = i*pi/32,(i+1)*pi/32
        m = block(0,1,.9,1.01,.27,1.91)
        t,_,d = m.vertices.T.copy()
        m.vertices[:,0] = d*np.sin(a+(b-a)*t)
        m.vertices[:,2] = d*np.cos(a+(b-a)*t)
        yield ('gold','lotus','jade','lotus')[i%4],m
    yield 'gold',column(0,0,.27,.76,1.01)


def column(x,z,r,a,b):
    m = trimesh.creation.cylinder(r,b-a,24)
    m.apply_transform(trimesh.transformations.rotation_matrix(pi/2,[1,0,0]))
    return m.apply_translation((x,(a+b)/2,z))


def members():
    yield 'pond',block(-39,39,-1,-.65,-33,33)
    yield 'base',block(-24,24,-.65,0,-17,17)
    for x in range(-21,22,6):
        yield 'tie',block(x-.36,x+.36,5,5.46,-16,16)
        yield 'jade',block(x-.32,x+.32,12.8,13.2,-19,19)
        for z in range(-15,16,6):
            outside = abs(x)==21 or abs(z)==15
            yield 'ishi',block(x-.8,x+.8,0,.4,z-.8,z+.8)
            yield 'pier', (block(x-.55,x+.55,.4,5,z-.55,z+.55) if outside
                           else column(x,z,.56,.4,5))
            yield 'pillar',column(x,z,.39,6,10)
            yield from mitesaki(x,11,z,1 if z>0 else -1)
            for j in range(8):
                yield ('gold','jade','lotus','cinnabar')[j%4],column(x,z,.4,10+j*.125,10.125+j*.125)
    for z in range(-15,16,6):
        yield 'cinnabar',block(-24,24,13.2,13.6,z-.33,z+.33)
        for x in range(-21,21,6):
            yield 'tie',block(x+.36,x+5.64,5,5.46,z-.34,z+.34)
    for j in range(64):
        z = -16+j*.5
        yield 'runner',block(-22,22,5.46,5.8,z,z+.18)
    kit = list(well())
    for x in range(-18,19,6):
        for z in range(-12,13,6):
            for role,m in kit:
                yield role,m.copy().apply_translation((x,13.6,z))
            for i in range(12):
                for j in range(12):
                    a,b = x-3+i*.5,z-3+j*.5
                    yield ('board','honey')[(i//3+j//3)%2],block(a,a+.5,5.8,6,b,b+.5)
            if x and z:
                for s in (-1,1):
                    a = x+s*1.45
                    yield 'table',block(a-.5,a+.5,6,6.38,z-2,z+2)
                    for j in range(6):
                        b = z-1.65+j*.66
                        yield 'gold',column(a,b,.23,6.38,6.43)
                        yield 'mat',block(a-.45+s,a+.45+s,6,6.06,b-.3,b+.3)
    for s in (-1,1):
        yield 'board',block(21*s-.5+.5*s,21*s+.5+.5*s,5.8,6,-15,15)
        yield 'board',block(-22,22,5.8,6,15.5*s-.5,15.5*s+.5)
        for j in range(30):
            z = -16-.32*j
            yield 'tread',block(12*s-2,12*s+2,-.65,6-.2*j,z-.32,z)
        yield 'bridge',block(12*s-2,12*s+2,-.65,0,-33,-25.6)
        for i in range(176):
            x = -21.875+i*.25
            if s<0 and abs(abs(x)-12)<2:
                continue
            yield 'baluster',block(x-.045,x+.045,6,7,15.8*s-.06,15.8*s+.06)
            yield 'jade',block(x-.125,x+.125,7,7.16,15.8*s-.12,15.8*s+.12)
    for s in (-1,1):
        yield 'purlin',block(-24,24,13.6,14.72,s*18.85-.15,s*18.85+.15)
        for x in range(-21,22,6):
            yield 'shoe',block(x-.32,x+.32,13.2,13.6,s*18.85-.15,s*18.85+.15)
    for x in (-3,3):
        yield 'king',block(x-.18,x+.18,13.2,23.9,-.18,.18)
    yield from sori(25,19,18.8,9,14.9,rows=24)
    yield 'ridge',block(-6.2,6.2,23.9,24.6,-.2,.2)
    for s in (-1,1):
        for j in range(9):
            yield 'cap',block(s*(6+j*.25)-.13,s*(6+j*.25)+.13,24+.025*j*j,24.7+.025*j*j,-.24,.24)
