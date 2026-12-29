"""Takayama Age — speculative festival float elevators, metres, Y up."""
from .akita import rod
from .kigumi import block, sori
from .woolhall import cut_stock


def ladder(height, stop):
    """One continuous hinoki rack, sliding collar and removable tusked bolt."""
    if not 1 <= stop < height:
        raise ValueError('off rack')
    slots = [v for i in range(1,height) for v in (i-.14,i+.14)]
    yield 'rack',cut_stock([-.42,-.18,.18,.42],[0,*slots,height],[-.36,.36],
                           lambda i,j,k: i!=1 or j%2==0)
    shoe = cut_stock([-.7,-.42,-.18,.18,.42,.7],[-.52,-.14,.14,.52],[-.66,-.36,.36,.66],
                     lambda i,j,k: not (k==1 and 1<=i<=3 or i==2 and j==1))
    bolt = cut_stock([-.18,.18],[-.14,-.06,.06,.14],[-1,-.8,-.66,.66],
                     lambda i,j,k: j!=1 or k!=1)
    for role,m in [('shoe',shoe),('bolt',bolt),('tusk',block(-.38,.38,-.06,.06,-.8,-.66)),
                   ('head',block(-.3,.3,-.24,.24,.66,.83))]:
        yield role,m.apply_translation([0,stop,0])


def float_house():
    yield 'carrier',block(-4.3,4.3,-.36,.36,-.6,.6)
    for j in range(30):
        yield 'board',block(j*.26-3.9,(j+1)*.26-3.9,.36,.62,-3.7,3.7)
    for s in (-1,1):
        for t in (-1,1):
            x,z = s*2.2,t*2.2
            yield 'gold',block(x-.2,x+.2,.62,6.7,z-.2,z+.2)
            yield 'stay',rod((s*4.3,.3,0),(x,3,z),.13)
        for j in range(15):
            x = (j-7)*.46
            yield 'renji',block(x-.06,x+.06,.62,1.62,s*3.5-.06,s*3.5+.06)
            yield 'lamp',rod((x,2.65,s*3.15),(x,3.52,s*3.15),.21)
        yield 'gold',block(-3.5,3.5,1.62,1.76,s*3.5-.09,s*3.5+.09)
        yield 'beam',block(-3.57,3.57,3.52,3.83,s*3.15-.17,s*3.15+.17)
        for t in (-1,1):
            yield 'beam',block(t*2.2-.16,t*2.2+.16,3.21,3.52,min(s*2.2,s*3.3),max(s*2.2,s*3.3))
        yield 'silk',block(-2,2,4.65,6.33,s*2-.05,s*2+.05)
        for j in range(-3,4):
            yield 'crest',rod((j*.55,5.48,s*2.05),(j*.55,5.48,s*2.15),.21)
    for w,y in [(4,3.6),(3.35,6.15)]:
        yield from sori(w,w,w-.25,1.38,y)
    yield 'spire',rod((0,6.25,0),(0,9,0),.38)


def gallery(levels,stop):
    h = levels*8
    yield 'ishi',block(-9,9,-1,0,-9,9)
    for s in (-1,1):
        for role,m in ladder(h,stop):
            yield role,m.apply_translation([5*s,0,0])
    for role,m in float_house():
        yield role,m.apply_translation([0,stop,0])
    for level in range(levels):
        y = level*8
        for s in (-1,1):
            for j in range(10):
                x = s*(6.15+j*.3)
                yield 'board',block(x-.15,x+.15,y,y+.35,-8,8)
            for j in range(8):
                z = s*(5.75+j*.3)
                yield 'board',block(-6,6,y,y+.35,z-.15,z+.15)
            for z in (-7,-3.5,0,3.5,7):
                x = 7.6*s
                yield 'hashira',block(x-.31,x+.31,y+.35,y+6.5,z-.31,z+.31)
                for j in range(4):
                    w = .4+.16*j
                    yield 'masu',block(x-w,x+w,y+6.5+j*.25,y+6.75+j*.25,z-.4,z+.4)
            yield 'tie',block(x-.32,x+.32,y+7.5,y+8,-8,8)
            yield 'beam',block(-7.28,7.28,y+7.5,y+8,s*7-.32,s*7+.32)
            yield 'nuki',block(-7.3,7.3,y+1.45,y+1.66,s*7.8-.1,s*7.8+.1)
            for j in range(54):
                u = (j-26.5)*.27
                yield 'renji',block(u-.05,u+.05,y+.35,y+1.45,s*7.8-.05,s*7.8+.05)
                if abs(u)>5 or s<0:
                    yield 'screen',block(u-.1,u+.1,y+1.66,y+7.5,s*7.7-.05,s*7.7+.05)
            for j in range(21):
                u = (j-10)*.68
                yield 'cord',rod((u,y+5.9,s*7.3),(u,y+7.8,s*7.3),.03)
                yield 'chochin',rod((u,y+6.1,s*7.3),(u,y+7.2,s*7.3),.29)
        if level+1<levels:
            yield from sori(9,9,1.6,1.2,y+6.8,rows=4)
    yield 'lintel',block(-7.65,7.65,h,h+.55,-.4,.4)
    yield from sori(9,9,8.7,5,h+.1,rows=16)
    yield 'spire',rod((0,h+.55,0),(0,h+10,0),.48)
    for i in range(8):
        yield 'gold',rod((0,h+5.4+i*.5,0),(0,h+5.6+i*.5,0),1.65-.15*i)


def members():
    for i in range(-3,4):
        for role,m in gallery(6-abs(i),5+8*(3-abs(i))):
            yield role,m.apply_translation([18*i,0,0])
