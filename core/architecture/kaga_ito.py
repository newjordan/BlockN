"""Kaga Ito — a festival-scale silk assay hall before the linked castle. Y up.
Warp spans stretch to the middle harness; no thread dynamics or weft deposition.
"""
from .garan import place
from .kigumi import block, mitesaki, sori, wedged_bent
from .renritsu import members as castle
from .woolhall import cut_stock

BAYS = range(-10,51,12)
Z = -30


def yoke(w=.09):
    """Twin projecting tenons share a vertical locking blade outside the post."""
    ys = [-.7,-.4,-.26,-.1,.1,.26,.4,.7]
    zs = [-.36,-.16,.16,.36]
    yield 'stile',cut_stock([-.36,.36],ys,zs,lambda i,j,k:not(k==1 and j in (2,4)))
    yield 'comb',cut_stock([-1.36,-.36,.36,.56,.75],ys[1:-1],[-.26,-.16,-w,w,.16,.26],
                          lambda i,j,k:i==0 or (k in (1,2,3) and j in (1,3) and (i,k)!=(2,2)))
    yield 'blade',block(.36,.56,-.56,.56,-w,w)


def frame():
    for s in (-1,1):
        x = 4.6*s
        for z in (-5,5):
            yield 'leg',block(x-.36,x+.36,0,6.3,z-.36,z+.36)
            for role,m in place(yoke(),x,z,1-s):
                yield role,m.apply_translation([0,7,0])
            yield 'gold',block(x-.38,x+.38,7.7,8,z-.38,z+.38)
        yield 'side',block(x-.18,x+.18,6.7,7.3,-4.64,4.64)
        z = s*5
        yield 'beam',block(-3.24,3.24,6.6,7.4,z-.26,z+.26)
        yield 'roller',block(-4.24,4.24,3.36,3.64,z-.12,z+.12)
        for i in range(17):
            u = (i-8)*.38
            yield 'reel',block(u-.14,u+.14,2.94,4.06,z-.32,z+.32)
            yield 'gold',block(u-.15,u+.15,3.2,3.28,z-.34,z+.34)
        for y in (.5,1.2,2):
            yield 'rail',block(x-.15,x+.15,y,y+.18,-4.64,4.64)
    for i in range(32):
        x = (i-15.5)*.2
        yield 'indigo' if i%2 else 'rose',block(x-.082,x+.082,1,3.5,-5.38,-5.34)
        for j in range(4):
            h = 1.15+.46*j+.09*abs(i%8-4)
            yield 'gold',block(x-.082,x+.082,h,h+.12,-5.4,-5.38)


def moving():
    for x in BAYS:
        yield 'boat',block(x-4.15,x-3.25,3.36,3.64,Z-.19,Z+.19)
        yield 'bobbin',block(x-3.93,x-3.47,3.64,3.77,Z-.12,Z+.12)
        for parity in range(2):
            for side in (-1,1):
                for i in range(parity,32,2):
                    u = x+(i-15.5)*.2
                    a,b = sorted((Z,Z+5*side))
                    yield 'rose' if not parity else 'indigo',block(u-.064,u+.064,3.47,3.53,a,b)


def hall():
    for x in range(-16,57,6):
        yield from place(wedged_bent(8,0,0,10),x,0,1)
        yield 'joist',block(x-.24,x+.24,-.62,-.22,-9,9)
        for s in (-1,1):
            yield 'ishi',block(x-.5,x+.5,-1,-.62,8*s-.5,8*s+.5)
            yield from mitesaki(x,10,s*8,s)
    for j in range(72):
        z = -9+j*.25
        yield 'board',block(-17,57,-.22,0,z,z+.25)
    for s in (-1,1):
        yield 'keta',block(-17,57,11.8,12.2,s*9.2-.2,s*9.2+.2)
    yield from place(sori(39,11,10.9,6,12.2,10),20,0)
    yield 'ridge',block(-8.3,48.3,18.2,18.8,-.23,.23)
    for x in BAYS:
        yield from place(frame(),x,0)


def members():
    yield 'earth',block(-21,61,-2,-1,-43,50)
    yield 'court',block(-20,60,-1,0,-21,49)
    yield from castle()
    yield from place(hall(),0,Z)
    yield from moving()
