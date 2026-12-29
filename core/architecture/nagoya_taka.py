"""Nagoya Taka — speculative castle falconry automata. Metres, Y up."""
import numpy as np
from .garan import place
from .hikone_kaidan import journal
from .kigumi import block, mitesaki, sori, wedged_bent
from .renritsu import turret
from .sanmon import members as gate
from .tenshukaku import members as keep
from .woolhall import cut_stock

BAYS = range(-39,40,13)


def socket(w=.045):
    """Flared quill seated from the side; vertical drift prevents sliding out."""
    X = [.32,.4,.56-w,.56+w,.72,.94]
    Y = [-.29,-.09,.09,.29]
    Z = [-.19,-w,w,.19]
    def flare(m):
        x,y,z = m.vertices.T
        mask = abs(y)<.1
        y[mask] *= 1+1.5*np.maximum(0,.72-x[mask])
        return m
    yield 'socket',flare(cut_stock(X[:-1],Y,Z,lambda i,j,k:not ((i and j==1) or i==2 and k==1)))
    yield 'quill',flare(cut_stock(X[1:],Y[1:3],Z,lambda i,j,k:not(i==k==1)))
    yield 'drift',block(X[2],X[3],-.34,.34,-w,w)


def bearing(a,b,r,outer=None):
    m = journal(a,b,r,outer)
    m.vertices[:] = m.vertices[:,[1,2,0]]
    return m


def primary(i):
    yield 'hub',bearing(-.19,.19,.123,.32)
    yield from socket()
    end = 4.8-.045*(i-2)**2
    cuts = [.94,1.6,2,2.25,2.6,end-.38,end]
    for j,(a,b) in enumerate(zip(cuts,cuts[1:])):
        m = block(a,b,-.09,.09,-.19,.19)
        x,y,z = m.vertices.T
        z *= 1-.7*np.maximum(x-end+.38,0)/.38
        yield ('ivory','umber','gold','umber','ink','ivory')[j],m
        if j<5:
            yield 'shaft',block(a,b,.09,.12,-.025,.025)


def groups():
    for x in BAYS:
        for s in (-1,1):
            for i in range(8):
                yield (x+s*1.5,6,(i-3.5)*.4),place(primary(i),0,0,1-s)


def hawk():
    yield 'perch',block(-1.8,1.8,3.7,4,-.35,.35)
    for s in (-1,1):
        x = .52*s
        yield 'talon',block(x-.15,x+.15,4,5,-.19,.19)
        for d in (-.15,0,.15):
            yield 'gold',block(x+d-.05,x+d+.05,4,4.12,-.57,-.19)
        yield 'spindle',bearing(-2.35,2.35,.12).apply_translation([s*1.5,6,0])
        for z in (-1.95,1.95):
            yield 'pillow',bearing(z-.35,z+.35,.12,.35).apply_translation([s*1.5,6,0])
    yield "umber",block(-.98,.98,5,6.6,-2.3,2.3)
    for s in (-1,1):
        for z in (-1.95,1.95):
            yield "umber",block(1.065*s-.085,1.065*s+.085,5.65,6.35,z-.35,z+.35)
    yield 'ivory',block(-.93,.93,6.6,8,-2.5,-.62)
    yield 'ink',block(-.97,.97,8,8.2,-2.56,-.58)
    for s in (-1,1):
        yield 'ink',block(.61*s-.2,.61*s+.2,7.29,7.62,-2.59,-2.5)
        yield 'gold',block(.61*s-.08,.61*s+.08,7.38,7.55,-2.62,-2.59)
    yield 'gold',block(-.32,.32,6.92,7.34,-3.29,-2.5)
    yield 'gold',block(-.21,.21,6.6,6.92,-3.29,-3)
    for i in range(-3,4):
        x = i*.32
        yield 'ink' if i%2 else 'ivory',block(x-.15,x+.15,5.4,5.6,2.3,5-.09*i*i)


def members():
    yield 'court',block(-51,51,-1,0,-15,70)
    yield from place(keep(),0,48)
    yield from place(gate(),0,20)
    for s in (-1,1):
        yield from place(turret(s,False,3),32*s,22)
    yield 'dais',block(-46,46,0,1.8,-6,6)
    for i in range(48):
        yield 'board',block(-46,46,1.8,2,i/4-6,i/4-5.75)
    for x in BAYS:
        yield from place(hawk(),x,0)
        yield 'mast',block(x-.3,x+.3,2,3.7,-.3,.3)
        for i in range(10):
            yield 'tread',block(x-3,x+3,0,2-.2*i,-6.4-.4*i,-6-.4*i)
    for c in range(-45,46,9):
        yield from place(wedged_bent(5.5,0,2,12),c,0,1)
        for s in (-1,1):
            yield from mitesaki(c,12,s*5.5,s)
    for s in (-1,1):
        yield 'keta',block(-46,46,13.8,14.2,s*6.7-.2,s*6.7+.2)
    yield from sori(48,8,7.6,5,14.2,13)
    yield 'ridge',block(-40.4,40.4,19.2,19.7,-.25,.25)
    for pivot,stock in groups():
        for role,m in stock:
            yield role,m.apply_translation(pivot)
