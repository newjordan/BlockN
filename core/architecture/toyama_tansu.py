"""Toyama medicine fair. Speculative monumental dispensary, metres, Y up."""
import numpy as np
from .garan import place
from .kigumi import block
from .sanmon import members as gate
from .renritsu import turret, watari
from .woolhall import cut_stock

BANKS = [x+d for x in (-39,0,39) for d in (-10,-5,5,10)]
ROWS = 6


def slide(w=.06):
    """Two captive T ways, milled back-to-back in the travelling middle rail."""
    xs = [-.16,-.11,-w,w,.11,.16]
    def void(i,j):
        return j==1 and 1<=i<=3 or j==2 and i==2
    yield 'bed',cut_stock(xs,[0,.06,.14,.2],[-1,1],lambda i,j,k:not void(i,j))
    yield 'shuttle',cut_stock(xs,[.06,.14,.2,.26,.34,.4],[-1,1],
                              lambda i,j,k:void(i,j+1) if j<2 else not void(i,j-2))
    yield 'shoe',cut_stock(xs,[.26,.34,.4,.46],[-1,1],lambda i,j,k:j==2 or void(i,j+1))


def case():
    yield 'plinth',block(-1.8,1.8,0,.24,-1,1)
    for s in (-1,1):
        yield 'lacquer',block(1.7*s-.1,1.7*s+.1,.24,7.44,-1,1)
    for j in range(ROWS):
        y = .24+1.2*j
        yield 'shelf',block(-1.6,1.6,y,y+.12,-1,1)
        for x in (-1,1):
            r,m = next(slide())
            yield r,m.apply_translation([x,y+.12,0])
    yield 'cornice',block(-1.94,1.94,7.44,7.63,-1.14,1.14)


def tray():
    yield 'base',block(-1.56,1.56,.46,.54,-1,1)
    for z in (-.95,.95):
        yield 'lacquer',block(-1.56,1.56,.54,1.04,z-.05,z+.05)
    for x in (-1.51,-.75,0,.75,1.51):
        yield 'divider',block(x-.05,x+.05,.54,1.04,-.9,.9)
    for j in range(4):
        x = .75*j-1.125
        yield 'paper',block(x-.26,x+.26,.64,.94,-1.02,-1)
        for k in range(5):
            z = -.68+.34*k
            yield ('leaf','root','ochre','indigo')[j],block(x-.27,x+.27,.54,.86,z-.14,z+.14)
    for x in (-.75,.75):
        yield 'gold',block(x-.07,x+.07,.72,.86,-1.19,-1.02)
    yield 'pull',block(-.88,.88,.72,.86,-1.3,-1.19)


def stroke(i,j,t):
    # Each successive tray retreats further to expose the contents below.
    u = np.clip((np.minimum(t,12-t)-.25*i-.18*(5-j))/2,0,1)
    return (1.42-.23*j)*(1-u*u*(3-2*u))


def moving():
    for i,x in enumerate(BANKS):
        for j in range(ROWS):
            d = stroke(i,j,0)
            y = .36+1.2*j
            for index in (1,2):
                for a in (-1,1):
                    r,m = list(slide())[index]
                    yield r,m.apply_translation([x+a,y,-9-index*d])
            for r,m in tray():
                yield r,m.apply_translation([x,y,-9-2*d])


def members():
    yield 'court',block(-60,60,-1,0,-18,36)
    for x in (-39,0,39):
        yield from place(gate(),x,0,scale=1 if x else 1.3)
        yield from place(turret(1 if x>=0 else -1,True,3 if x else 5),x,24)
        if x<39:
            yield from place(watari(26.6),x+6.2,24)
    for x in BANKS:
        yield from place(case(),x,-9)
    yield from moving()
