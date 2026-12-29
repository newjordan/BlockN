"""Eight-storehouse ink festival around a five-storey pagoda. Y up, metres."""
from math import pi
from . import kyozo
from .garan import place, tower
from .kigumi import block
from .woolhall import cut_stock
from .yumedono import drum, sector, SPLAY


def collar():
    """Two hinoki jaws around the octagonal shaft; drop in flush butterfly keys."""
    t = .36*SPLAY
    jaw = cut_stock([-.8,-.68,-.48,-.36,-t,t,.36,.48,.68,.8], [1.3,1.5],
                    [0,.12,t,.36,.8],lambda i,j,k: not (
                        (3<=i<=5 and k<3) or (i in (1,7) and k==0)))
    for p in jaw.vertices:
        x,_,z = p
        if abs(x)==z==.36:
            p[0] *= (1+SPLAY)/2
            p[2] *= (1+SPLAY)/2
        if z==0 and abs(x) in (.48,.68):
            p[0] = (x+(.58 if x>0 else -.58))/2
    yield 'north',jaw
    yield from kyozo.turn([('south',jaw.copy())],pi)
    for x in (-.58,.58):
        key = cut_stock([-.1,.1],[1.3,1.5],[-.12,0,.12],lambda *_: True)
        key.vertices[key.vertices[:,2]==0,0] *= .5
        yield 'butterfly',key.apply_translation([x,0,0])


def spindle():
    yield 'kingpost',drum(.36,1.04,6.92)
    yield from collar()


def library(angle):
    yield from kyozo.hall()
    yield from kyozo.roof()
    for i in range(8):
        yield from kyozo.turn([('race',sector(.4,.8,1,1.3)),
                               ('journal',sector(.4,.8,6.48,6.77))],i*pi/4)
        yield from kyozo.turn(kyozo.cabinet_face(),angle+i*pi/4)
    for s in (-1,1):
        yield 'keeper',block(-8.3,8.3,6.48,6.77,s-.2,s+.2)
        yield 'journalpost',block(s*8.1-.2,s*8.1+.2,1,6.48,-1.2,1.2)
    yield from kyozo.turn(spindle(),angle)


def members(angle=0):
    yield 'gravel',block(-48,48,-.4,0,-48,48)
    yield from place(tower(),0,0,scale=1.45)
    for i in range(4):
        for x in (0,32):
            yield from place(place(library(angle+x*pi/512),x,32),0,0,i)
