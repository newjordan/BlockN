"""Imagined Māori-inspired great meeting house. Abstract relief, not a replica.
Rigid envelope of each flax binding; dimensions in metres, Y up.
"""
import numpy as np
from .garan import slope, place
from .kigumi import block
from .woolhall import cut_stock


def crown():
    """Paired strap tunnels below the seat register with rebates atop the ridge."""
    slots = [-.6,-.36,-.18,.18,.36,.6]
    yield 'fork',cut_stock([-1,-.6,.6,1],[14,15.36,15.46,16,17.1],slots,
        lambda i,j,k: not ((j==3 and i==1) or (j==1 and k in (1,3))))
    # Stepped pendant teeth cut into the underside, outside the bearing zone.
    teeth = [-6,-5,-4.6,-4,-3,-2.6,-2,-1]
    ends = teeth+[-v for v in reversed(teeth)]
    yield 'tahuhu',cut_stock([-.6,.6],[16,16.24,17.3,17.4],ends[:8]+slots+ends[8:],
        lambda i,j,k: not ((j==2 and k in (9,11)) or (not j and k in (1,4,16,19))))
    for z in (-.36,.18):
        yield 'flax',cut_stock([-1.1,-1,1,1.1],[15.36,15.46,17.3,17.4],[z,z+.18],
                                lambda i,j,k: i!=1 or j!=1)


def profile(x):
    u = np.maximum(abs(x)-.6,0)
    return 17.4-.34*u-.016*u*u


def canopy():
    stations = [*range(-20,0),-.6,.6,*range(1,21)]
    for a,b in zip(stations,stations[1:]):
        def pitch(x,z):
            return profile(a)+(profile(b)-profile(a))*(x-a)/(b-a)
        for z in range(-41,42,2):
            yield slope('rib',a,b,z-.21,z+.21,pitch,.55)
        yield slope('batten',a,b,-42,42,lambda x,z:pitch(x,z)+.55,.14)
        for j in range(336):
            z = j/4-42
            yield slope(('reed','rush','reed')[(j+7*int(a))%3],a,b-.002,z,z+.248,
                        lambda x,z:pitch(x,z)+.69,.23)
    for a in range(-20,20):
        b = a+1
        for z in (-42.5,42):
            yield slope('barge',a,a+1,z,z+.5,lambda x,z:pitch(x,z)-.75,1.7)
            for h in (-.55,.69):
                yield slope('shell',a,a+1,z-.05,z,lambda x,z:pitch(x,z)+h,.1)
            # Alternating rising and falling inlay across the porch fascia.
            yield slope('ebony',a,a+1,z-.06,z,
                        lambda x,z:pitch(x,z)+.8*(-1)**a*(x-a-.5),.2)
    yield 'cap',block(-.38,.38,18.32,18.7,-42.5,42.5)


def walls():
    for s in (-1,1):
        x = 17*s
        for z in range(-41,42,2):
            yield 'pou',block(x-.35,x+.35,0,profile(17)-.6,z-.3,z+.3)
        plate = block(x-.35,x+.35,profile(17)-.6,profile(17),-42,42)
        for v in plate.vertices:
            if v[1]>profile(17)-.1:
                v[1] = .65*profile(17)+.35*profile(18 if abs(v[0])>17 else 16)
        yield 'plate',plate
        for z in range(-31,41,2):
            yield 'ebony',block(x-.09,x+.09,5.6,profile(17)-.6,z+.3,z+1.7)
            for i in range(28):
                h = i*.2
                yield 'panel',block(x-.09,x+.09,h,h+.2,z+.3,z+1.7)
                for t in (-1,1):
                    u = z+1+t*(.1+.125*abs(i%8-4))
                    yield ('shell' if i%8<4 else 'ebony'),block(x-.14,x+.14,h,h+.2,u-.09,u+.09)
    for z in (-31,41):
        for a in range(-17,17):
            base = 5 if z<0 and -6<=a<-2 else 0
            m = block(a,a+1,base,20,z-.16,z+.16)
            top = m.vertices[:,1]>19
            m.vertices[top,1] = profile(m.vertices[top,0])
            yield 'barge' if a%2 else 'board',m
            for i in range(base, int(min(profile(a),profile(a+1)))):
                yield 'shell',block(a+.37,a+.63,i+.15,i+.85,z-.21,z-.16)


def members():
    yield 'earth',block(-21,21,-1,-.3,-44,43)
    for i in range(-72,72):
        yield 'board',block(i/4,i/4+.25,-.3,0,-42,42)
    for z in range(-36,37,12):
        yield 'mast',block(-1,1,0,14,z-.6,z+.6)
        yield from place(crown(),0,z)
    yield from walls()
    yield from canopy()
