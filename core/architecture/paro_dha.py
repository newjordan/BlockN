"""Dha — imagined Bhutanese winter shoots below the utse. Y up, metres."""
import numpy as np
from .garan import place, slope
from .hida import timber
from .kigumi import block
from .paro_rabsel import tower
from .stave import _round_stock as disc
from .woolhall import cut_stock


def tails(depth=.07):
    """Two transverse butterfly keys per bed, inserted from opposite cheeks."""
    if not 0 < depth < .15:
        raise ValueError('wing flare')
    def flare(m):
        x,y,z = m.vertices.T
        for center in (-.55,.55):
            sel = np.isclose(abs(z-center),.1) & ~np.isclose(y*2,np.rint(y*2))
            z[sel] += depth*np.sign(z[sel]-center)
        return m
    grid = [-.65,-.45,.45,.65]
    for n,role in enumerate(('heel','reach','prow')):
        h = n*.5
        billet = cut_stock([-.36,.36],[h,h+.15,h+.35,h+.5],[-1-.7*n,*grid,1.6],
                           lambda i,j,k: k not in (1,3) or j==1 or (n,j) in ((0,0),(2,2)))
        yield role,flare(billet)
        if n:
            for s in (-1,1):
                xs = sorted([-.36,.36,s*.62])
                yield 'butterfly',flare(cut_stock(xs,[h-.15,h,h+.15],
                    grid[:2] if s<0 else grid[2:],lambda *_: True))


def courses(role,y0,y1,z0,z1):
    # Butt joints on the bent centres rather than 73 m stock.
    for x in range(-36,36,3):
        yield role,block(x-(.5 if x==-36 else 0),x+(3.5 if x==33 else 3),y0,y1,z0,z1)


def tribune():
    stock = list(tails())
    for n in range(4):
        h,z = 4+6*n,-1.5*n
        deck = h+1.8
        for x in range(-36,37,3):
            for u in (z,3,7):
                if not n:
                    yield 'ishi',block(x-.52,x+.52,-.5,0,u-.52,u+.52)
                yield 'mast',block(x-.3,x+.3,deck-6 if n else 0,h-(.99 if u==z else .4),u-.3,u+.3)
            for role,m in stock:
                yield role,m.copy().apply_translation([x,h,z])
            yield 'joist',block(x-.3,x+.3,h,h+1.5,z+1.6,7.4)
            yield 'brace',timber((x,h-2.9,7),(x,h-.4,4),.24)
            for j,w in enumerate((.45,.63,.85)):
                yield ('jade','gold','red')[j],block(x-w,x+w,h-.99+j*.19,h-.8+j*.19+(.02 if j==2 else 0),z-.46,z+.46)
        for u in (z,3,7):
            yield from courses('beam',h-.4,h,u-.42,u+.42)
        for j in range(32+5*n):
            a = z-2.3+j*.3
            yield from courses('board',h+1.5,deck,a,a+.3)
        for x in range(-36,36,3):
            yield 'jade',block(x,x+3,deck,deck+1,z-2.28,z-2.1)
            for j in range(9):
                a = x+(j+.5)/3
                yield 'gold' if j%2 else 'red',block(a-.08,a+.08,deck+.1,deck+.92,z-2.37,z-2.28)
                yield 'red',block(a-.05,a+.05,deck+1,deck+1.55,z-2.28,z-2.1)
            for j in range(6):
                a = .9+j*.94
                yield 'seat',block(x,x+3,deck,deck+.26+j*.28,a,a+.69)
        yield 'red',block(-36,36,deck+1.55,deck+1.72,z-2.36,z-2)
    for x in range(-36,37,3):
        for u in (-6,0,7):
            yield 'mast',block(x-.25,x+.25,23.8,32-abs(u)*.5,u-.25,u+.25)
        for s in (-1,1):
            yield 'rafter',timber((x,32,0),(x,27.5,9*s),.32)
    for i in range(-76,76):
        for j in range(-9,9):
            yield slope('snow' if i%6 else 'slate',i*.5,i*.5+.5,j,j+1,lambda x,z:32.17-abs(z)*.5,.19)
    yield 'ridge',block(-38,38,32.35,32.84,-.31,.31)


def members():
    yield 'snow',block(-40,40,-2,-.5,-56,76)
    yield 'ishi',block(-20,20,-.5,0,38,74)
    yield from place(tower(8),0,56,scale=1.2)
    for s in (-1,1):
        yield from place(tribune(),24*s,-6,1 if s<0 else 3)
        for x in (-4,4):
            z = -6+s*36
            yield 'mast',block(x-.22,x+.22,-.5,5,z-.24,z+.24)
            for j,role in enumerate(('red','snow','jade','gold','red')):
                yield role,disc([x,3,z-s*(.24+j*.1)],[x,3,z-s*(.34+j*.1)],1.6-.31*j)
