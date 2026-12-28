"""Travancore palace study: four terracotta wings and reclining charupadi seats."""
import numpy as np
from .garan import place
from .kigumi import block, solid, _U, _V, _W
from .tenshukaku import stair
from .woolhall import cut_stock


def console():
    """Complementary half laps, two counter-driven teak pins in raked coordinates."""
    xs = [-.14,0,.14]
    ys = [-.16,-.055,.055,.16]
    zs = [-.22,-.16,-.06,.06,.16,.22]
    arm = cut_stock(xs,ys,[-1.42,*zs,.34],lambda i,j,k:
                    k in (0,6) or i==0 and not (j==1 and k in (2,4)))
    back = cut_stock(xs,[-.42,*ys,1.25],zs,lambda i,j,k:
                     j in (0,4) or i==1 and not (j==2 and k in (1,3)))
    for role,m in [('arm',arm),('back',back),('inner',block(-.24,.24,-.055,.055,-.16,-.06)),
                   ('outer',block(-.24,.24,-.055,.055,.06,.16))]:
        x,y,z = m.vertices.T
        bore = np.isclose(abs(y),.055)&(abs(z)<.2)
        y[bore] *= 1+np.sign(z[bore])*x[bore]
        z += .43*y
        yield role,m


def window(y,b):
    yield "sill",block(-1.8,1.8,y,y+.29,b-.36,b+.22)
    for x in (-1.43,1.43):
        for role,m in console():
            yield role,m.apply_translation([x,y+.45,b+.8])
    yield 'seat',block(-1.74,1.74,y+.61,y+.71,b-.51,b+.64)
    for j in range(13):
        v = .16+j*.084+.06*_V
        yield 'slat',solid(np.column_stack((-1.29+2.58*_U,y+.45+v,b+.74+.43*v+.12*_W)))
    yield 'rail',block(-1.74,1.74,y+1.7,y+1.84,b+1.11,b+1.56)
    for j in range(26):
        x = -1.69+j*.132
        yield 'screen',block(x,x+.058,y+1.84,y+3,b+1.24,b+1.33)
    yield 'lintel',block(-2,2,y+3,y+3.16,b+1.11,b+1.56)
    for x in (-1.83,1.83):
        yield 'outrigger',block(x-.06,x+.06,y+2.83,y+3,b+.2,b+1.56)


def roof(a,b,y,top):
    run = b+1.85 if top else 4
    rise = run*.86 if top else 1.46
    for turn in range(4):
        w,d = (a,b) if turn%2==0 else (b,a)
        def slope():
            n = 4*w
            for i in range(n):
                q = 2*(i+_U)/n-1
                for j in range(16):
                    t = (j+_W)/16
                    yield 'kawara',solid(np.column_stack(((w+2-run+run*t)*q,
                        y+3.16+rise*(1-t)+.11*_V,d+2-run+run*t)))
                t = _W
                yield 'rafter',solid(np.column_stack(((w+2-run+run*t)*(2*(i+.38+.24*_U)/n-1),
                    y+2.98+rise*(1-t)+.18*_V,d+2-run+run*t)))
            yield 'fascia',block(-w-2,w+2,y+2.92,y+3.16,d+2,d+2.14)
        yield from place(slope(),0,0,turn)
    if top:
        h = y+3.16+rise
        yield 'ridge',block(b-a-.21,a-b+.21,h,h+.31,-.15,.15)
        for x in range(b-a,a-b+1,2):
            yield 'spire',block(x-.105,x+.105,h+.31,h+1.05,-.105,.105)
            yield 'king',block(x-.13,x+.13,y+3,h,-.13,.13)
        yield 'binder',block(-a,a,y+2.76,y+3,-.16,.16)


def wing(a,b,levels):
    yield 'plinth',block(-a-.7,a+.7,0,.84,-b-.7,b+.7)
    for i in range(5):
        yield 'tread',block(-1.8,1.8,0,.2*(i+1),b+2.3-.4*i,b+2.7-.4*i)
    for k in range(levels):
        y = 1+4*k
        top = k==levels-1
        if not top:
            yield from stair(y,(-1)**k)
        if top:
            yield "landing",block(-1.5, .1,y-.16,y,-2.5,2.5)
        for j in range(8*b):
            z = j*.25-b
            gap = k and -2.5<=z<2.5
            for l,r in ([(-a,-1.5),(1.5,a)] if gap else [(-a,a)]):
                yield 'board',block(l,r,y-.16,y,z,z+.25)
        if not top:
            for z in (2-b,b-2):
                yield "girder",block(2-a,a-2,y+3.58,y+3.84,z-.24,z+.24)
        for x in range(-a,a+1,4):
            for z in sorted(set([-b,-b+2,b-2,b])):
                yield 'column',block(x-.2,x+.2,y,y+2.72,z-.2,z+.2)
                yield 'capital',block(x-.32,x+.32,y+2.72,y+2.92,z-.32,z+.32)
                if not top and abs(z)==b-2 and abs(x)<=a-2:
                    yield 'stub',block(x-.16,x+.16,y+3.16,y+3.58,z-.16,z+.16)
            yield 'tie',block(x-.13,x+.13,y+2.92,y+3.16,-b-.31,b+.31)
        for turn in (0,2):
            for x in range(-a+2,a,4):
                if k:
                    yield from place(window(y,b),x,0,turn)
                elif abs(x)>2:
                    yield 'plaster',block(x-1.8,x+1.8,y,y+2.92,(-1)**(turn//2)*b-.1,(-1)**(turn//2)*b+.1)
        for s in (-1,1):
            x = s*a
            for j in range(6*b):
                z = j/3-b
                yield 'shutter',block(x-.09,x+.09,y,y+2.92,z,z+.29)
        yield from roof(a,b,y,top)
        a,b = a-2,b-2


def members():
    yield from place(wing(16,10,4),0,-25)
    yield from place(wing(16,8,2),0,24)
    for s in (-1,1):
        yield from place(wing(10,7,2),25*s,0,1 if s>0 else 3)
    for i in range(24):
        for j in range(24):
            yield 'court',block(i-12,i-11,-.14,0,j-12,j-11)
