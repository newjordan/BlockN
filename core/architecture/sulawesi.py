"""Sulawesi festival proposal: ten tongkonan flank a transverse council house."""
import numpy as np
from .garan import place
from .kigumi import block, wedged_bent
from .woolhall import cut_stock, brace


def lift(z):
    return 17+13*(abs(z)/20)**3


def fork(s):
    """One metre ridge splice bay; rake the entire through-key tunnel with the spar."""
    ys = [0,.32,.58,1]
    zs = [-.5,-.14,.14,.5]
    head = cut_stock([-.76,-.4,.4,.76],[-2,*ys],zs,
                     lambda i,j,k: j==0 or (i!=1 and not (j==2 and k==1)))
    spar = cut_stock([-.4,.4],ys,zs,lambda i,j,k: not (j==1 and k==1))
    parts = [('fork',head),('tongue',spar)]
    for top in (0,1):
        key = block(-1.2,1.2,.32,.58,-.14,.14)
        v = key.vertices
        mask = v[:,1]==(.32 if top else .58)
        v[mask,1] = .45+.07*v[mask,0]
        parts.append(('upper' if top else 'lower',key))
    for role,m in parts:
        v = m.vertices
        v[:,2] += s*16.5
        v[:,1] += lift(16)+(s*v[:,2]-16)*(lift(17)-lift(16))
        yield role,m
    mast = block(-.76,.76,.6,1,s*16.5-.5,s*16.5+.5)
    v = mast.vertices
    v[v[:,1]==1,1] = lift(v[v[:,1]==1,2])-2
    yield 'mast',mast
    yield 'ishi',block(-1,1,0,.6,s*16.5-1,s*16.5+1)


def surface(x,z):
    t = (abs(x)-.4)/8
    return lift(z)+1-(7+9*(abs(z)/20)**3)*t**.78


def roof():
    for s in (-1,1):
        yield from fork(s)
    for z in range(-20,20):
        if z not in (-17,16):
            m = block(-.4,.4,0,1,z,z+1)
            m.vertices[:,1] += lift(m.vertices[:,2])
            yield 'spar',m
        for s in (-1,1):
            for j in range(16):
                a,b = sorted((s*(.4+j*.5),s*(.9+j*.5)))
                for role,c,d,h in [('rib',z,z+.16,-.22),('bamboo',z,z+.5,0),
                                   ('straw' if j%4 else 'binding',z+.5,z+1,0)]:
                    m = block(a,b,h,0 if h else .17,c,d)
                    x,y,w = m.vertices.T
                    # Interpolate across the bay so subdivided sheets sit on straight ribs.
                    y += surface(x,z)*(z+1-w)+surface(x,z+1)*(w-z)
                    yield role,m
        m = block(-.4,.4,1,1.38,z,z+1)
        m.vertices[:,1] += lift(m.vertices[:,2])
        yield 'crest',m


def house():
    for z in range(-10,11,2):
        for x in (-6,-2,2,6):
            yield 'ishi',block(x-.55,x+.55,0,.5,z-.55,z+.55)
            yield 'pile',block(x-.31,x+.31,.5,4,z-.31,z+.31)
            for s in (-1,1):
                yield 'knee',brace(x+s*.42,2,z,s*(.46 if x*s==6 else 1.35),2)
        yield 'bearer',block(-7,7,4,4.5,z-.3,z+.3)
        yield from wedged_bent(6,z,4.75,10)
        yield 'king',block(-.26,.26,10.35,lift(z),z-.2,z+.2)
        yield 'tie',block(-6.5,6.5,10,10.35,z-.22,z+.22)
        for s in (-1,1):
            yield 'strut',brace(s*4,10.35,z,-s*3.63,5)
    for i in range(56):
        yield 'board',block(-7+i/4,-6.75+i/4,4.5,4.75,-11,11)
    for s in (-1,1):
        for z in range(-9,10,2):
            for j in range(14):
                y = 4.75+.3*j
                yield ('red','black','ochre','black')[j%4],block(s*6-.1,s*6+.1,y,y+.3,z-.8,z+.8)
        for i in range(-11,12):
            x = i*.5
            if abs(i)>2:
                yield 'screen',block(x-.24,x+.24,4.75,9,s*10-.1,s*10+.1)
            for j in range(16-abs(i)):
                y = 10.35+j*.42
                yield ('red','ochre','black','ivory')[(abs(i)+j)%4],block(x-.25,x+.25,y,y+.42,s*10-.12,s*10+.12)
        for j in range(19):
            z = s*(15.625-j*.25)
            yield 'tread',block(-1.3,1.3,j*.25,(j+1)*.25,z-.125,z+.125)
            if j:
                for x in (-1,1):
                    yield "string",block(x-.12,x+.12,max(0,j-2)*.25,j*.25,z-.125,z+.125)
    yield from roof()


def members():
    yield 'court',block(-65,65,-.6,0,-62,62)
    yield from place(house(),0,0,1,1.6)
    for s in (-1,1):
        for i in range(-2,3):
            yield from place(house(),25*i,40*s,0,1.1-.09*abs(i))
