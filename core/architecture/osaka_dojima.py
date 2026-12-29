"""Dōjima — imagined river bourse. Four three-place quote banks, metres Y up.
The two-sided drum indicators are theatrical, not a historical reconstruction.
"""
import numpy as np
from .awa_nami import gallery
from .garan import place
from .kigumi import block
from .mino import sleeve
from .renritsu import turret, watari
from .bonsho import rod
from .woolhall import cut_stock

BANKS = (-33,-11,11,33)
CENTERS = [x+d for x in BANKS for d in (6,0,-6)]
QUOTES = ('128145163182','132147159178')
DIGITS = ('75557','26227','71747','71717','55711','74717','74757','71111','75757','75717')


def fulcrum(w=.075):
    """Square arbor through two cheeks; flush fit after driving vertical draw pins."""
    xs = [-2.85]
    for s in (-1,1):
        x = s*2.3
        grid = [x-.42,x-w,x+w,x+.42]
        xs.extend(grid)
        yield 'cheekpost',cut_stock(grid,[-5.5,-.68,-.16,.16,.74],[-.42,-.16,-w,w,.16,.42],
            lambda i,j,k:not(j==2 and 1<=k<=3 or j>0 and i==1 and k==2))
        yield 'drawpin',block(x-w,x+w,-.68,.94,-w,w)
    yield 'arbor',cut_stock(xs+[2.85],[-.16,.16],[-.16,-w,w,.16],
                            lambda i,j,k:not(i in (2,6) and k==1))
    yield 'liner',sleeve(3.72,.16,.28,True)


def indicator(i):
    yield 'drum',sleeve(3.6,.29,.44,False,True)
    for j in range(12):
        x = -1.8+j*.3
        for a,b in ((-2.66,-.44),(.44,2.66)):
            yield 'cedar',block(x,x+.3,a,b,-.16,.16)
    for s in (-1,1):
        # Bridge the drum with two stiles; back number reads upright after a half turn.
        for x in (-1.53,1.53):
            for a,b in ((-2.66,-.44),(.44,2.66)):
                yield 'stile',block(x-.1,x+.1,a,b,.3*s-.14,.3*s+.14)
        digit = int(QUOTES[int(s>0)][i])
        for j,row in enumerate(DIGITS[digit]):
            for k in range(3):
                x,y = (k-1)*.94,s*(j-2)*1.02
                lit = int(row)&(1<<k)
                role = 'foil' if lit else ('indigo' if s<0 else 'red')
                yield role,block(x-.46,x+.46,y-.49,y+.49,.49*s-.05,.49*s+.05)
        for y in (-2.66,2.66):
            yield 'rim',block(-1.8,1.8,y-.09,y+.09,.49*s-.05,.49*s+.05)
    for x in (-1.53,1.53):
        for s in (-1,1):
            yield 'rim',block(x-.1,x+.1,-2.57,2.57,.49*s-.05,.49*s+.05)


def flip(i,t):
    bank,place_index = divmod(i,3)
    delay = bank*.75+(2-place_index)*.25
    u = np.clip(np.minimum(t,10-t)-delay,0,1)
    return np.pi*u*u*(3-2*u)


def moving():
    for i,x in enumerate(CENTERS):
        for r,m in indicator(i):
            yield r,m.apply_translation([x,5.5,0])


def members():
    yield 'canal',block(-56,56,-3,-1,-24,5)
    yield 'quay',block(-56,56,-3,0,5,44)
    for x in (-39,0,39):
        yield from place(turret(1 if x>=0 else -1,True,3 if x else 5),x,32)
    for x in (-39,0):
        yield from place(watari(26.6),x+6.2,32)
    for x in BANKS:
        yield from place(gallery(15 if abs(x)<20 else 11),x,13)
        for k in range(60):
            a = x-9+k*.3
            yield 'board',block(a,a+.3,-.24,0,-4,5)
        for z in (-3,0,3):
            yield 'girder',block(x-9,x+9,-.68,-.24,z-.5,z+.5)
            for d in (-6,0,6):
                for s in (-1,1):
                    a = x+d+s*2.3
                    yield 'pile',rod([a,-3,z],[a,-.68,z],.46)
        for k in range(17):
            for j in range(3):
                for level in range(3-j):
                    a,y = x-8+k,.34+.68*level
                    yield 'bale',rod([a,y,3+j*1.4],[a,y,4.34+j*1.4],.34)
                    for b in (.22,1.12):
                        ring = sleeve(.07,.34,.355)
                        ring.vertices[:] = ring.vertices[:,[1,2,0]]
                        yield "rope",ring.apply_translation([a,y,3.035+j*1.4+b])
    for x in CENTERS:
        for r,m in fulcrum():
            yield r,m.apply_translation([x,5.5,0])
    yield from moving()
