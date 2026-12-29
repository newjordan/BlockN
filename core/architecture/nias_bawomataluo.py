"""Bawömataluo-inspired hill street. Invented double-drawn ironwood diwa bents."""
import numpy as np
from .garan import place, slope
from .kigumi import block
from .nias import members as royal_house
from .woolhall import cut_stock


def saddle():
    """Cross in diagonal u=x-y,v=x+y coordinates. Level-cut both ends.

    Two square drifts taper in opposite directions across the lap. Moving
    only the bore rings keeps the bearing shoulders full width throughout.
    """
    grid = [-.6,-.34,-.16,.16,.34,.6]
    for rising in (True,False):
        long = [-6,*grid,6]
        def keep(i,j,k):
            a,b = (i,j-1) if rising else (j,i-1)
            return b not in range(5) or (k==int(rising) and not (a==b and a in (1,3)))
        m = cut_stock(grid if rising else long,long if rising else grid,[-.42,0,.42],keep)
        u,v,z = m.vertices.T
        for p in (-.25,.25):
            ring = (abs(u-p)<.1)&(abs(v-p)<.1)
            for coord in (u,v):
                coord[ring] += (coord[ring]-p)*p*z[ring]
        a,b = (u,v) if rising else (v,u)
        b[abs(b)==6] += a[abs(b)==6]
        m.vertices[:,:2] = np.column_stack(((u+v)/2,3.5+(v-u)/2))
        # Transform reverses neither the diagonal frame nor face winding.
        yield 'east' if rising else 'west',m
    for p in (-.25,.25):
        m = block(-.09,.09,-.09,.09,-.64,.64)
        u,v,z = m.vertices.copy().T
        m.vertices[:,0] = p+(u+v)*.5*(1+p*z)
        m.vertices[:,1] = 3.5+(v-u)*.5*(1+p*z)
        yield 'drift',m


def house():
    for z in range(-6,7,3):
        yield from place(saddle(),0,z)
        yield 'cap',block(-4.6,4.6,6.5,6.9,z-.45,z+.45)
        yield 'tie',block(-4.7,4.7,10,10.3,z-.15,z+.15)
        for s in (-1,1):
            x = 4*s
            yield 'ishi',block(x-1.8,x+.65,0,.5,z-.6,z+.6) if s>0 else block(x-.65,x+1.8,0,.5,z-.6,z+.6)
            yield 'pile',block(x-.31,x+.31,.5,6.5,z-.31,z+.31)
            yield 'post',block(x-.18,x+.18,7.3,10,z-.18,z+.18)
            for i in range(5):
                a,b = sorted((i*s,(i+1)*s))
                yield slope('spar',a,b,z-.13,z+.13,profile,.25)
        yield 'king',block(-.13,.13,10.3,17,z-.13,z+.13)
    for i in range(-4,5):
        yield 'joist',block(i-.1,i+.1,6.9,7.15,-7,7)
    for j in range(-35,35):
        yield 'floor',block(-4.2,4.2,7.15,7.3,j/5,(j+1)/5)
    for s in (-1,1):
        for i in range(20):
            a,b = sorted((s*i/4,s*(i+1)/4))
            for j in range(-24,24):
                yield slope('reed' if (7*i+j)%5 else 'straw',a,b,j/3,(j+1)/3,
                            lambda x,z:profile(x,z)+.25,.18)
        for j in range(27):
            w = (7-(j+1)/4)/1.45
            yield 'gableboard',block(-w,w,10+j/4,10.25+j/4,s*7-.09,s*7+.09)
        yield from place(screen(7,False),4.3*s,0,1 if s>0 else 3)
        yield from place(screen(4,s<0),0,7*s,0 if s<0 else 2)
    # Raised sleeping benches and a banded storage chest against the rear wall.
    for s in (-1,1):
        for i in range(6):
            a,b = sorted((s*(2+i/4),s*(2.25+i/4)))
            yield 'seat',block(a,b,7.67,7.8,-4,5)
        for z in (-3.8,0,4.8):
            yield 'rail',block(s*2.75-.75,s*2.75+.75,7.3,7.67,z-.1,z+.1)
    for i in range(7):
        yield 'ochre' if i in (1,5) else 'red',block(-1.6,1.6,7.3+i*.16,7.46+i*.16,5.4,6.5)
    yield 'ridge',block(-.25,.25,17.25,17.75,-8.6,8.6)
    for j in range(32):
        yield 'tread',block(-1,1,j*7.3/32-.2,(j+1)*7.3/32,-15+j/4,-14.75+j/4)
    for x in (-.8,.8):
        yield slope('stringer',x-.1,x+.1,-15,-7,lambda x,z:(z+15)*7.3/8-.45,.25)


def profile(x,z):
    return 17-1.45*abs(x)


def screen(n,door):
    for i in range(-4*n,4*n):
        if door and -4<=i<4:
            continue
        x = i/4
        yield 'board',block(x,x+.25,7.3,8.6,-.08,.08)
        yield 'grille',block(x,x+.08,8.6,10,-.06,.06)
        yield slope('red' if i%4<2 else 'ochre',x,x+.25,-.14,-.08,
                    lambda t,z:7.6+abs(t*2-2*round((x+.125))),.18)


def members():
    for i in range(5):
        z = 18*i-74
        h = 2*i
        yield 'earth',block(-32,32,-4,h,z-9,z+9)
        for s in (-1,1):
            for role,m in place(house(),s*21,z,3 if s>0 else 1):
                yield role,m.apply_translation([0,h,0])
        for j in range(10):
            yield 'approach',block(-5,5,h,h+.2*(j+1),z+5+.4*j,z+5.4+.4*j)
        for j in range(14):
            for k in range(-6,6):
                yield 'paving',block(k,k+1,h-.1,h+.02,z-9+j,z-8+j)
    yield 'earth',block(-32,32,-4,10,7,77)
    for role,m in place(royal_house(),0,46):
        yield role,m.apply_translation([0,10,0])
