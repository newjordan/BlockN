"""Tsurugi: speculative Hida sword dance citadel. Metres, Y up."""
from itertools import product
import numpy as np
from .garan import place
from .kigumi import block, sori, tokyo
from .mino import sleeve
from .tenshukaku import members as keep
from .woolhall import cut_stock


def guide(draft=.05):
    """Cross-drive both guidestocks of the through tenon below the slider lip."""
    X = [-.38,-.2,-.07,.07,.2,.38,.56,.94,1.12]
    Y = [5,5.12,5.25,5.39,5.52,5.7]
    Z = [-.38,-.2,-.19,-.07,.07,.19,.2,.38]
    def key(i,j,k):
        return j==1 and k==3 and i<5 or j==3 and i==2
    def core(i,k):
        return 1<=i<=3 and 1<=k<=5
    cap = cut_stock(X,Y,Z,lambda i,j,k: not (core(i,k) or key(i,j,k) or i==6 and 2<=k<=4))
    post = cut_stock(X[:6],[2,*Y,5.82],Z,lambda i,j,k: j==0 or core(i,k) and not key(i,j-1,k))
    # Blind cross-key bottoms on the projecting arm.
    for r,m in [('guidestock',cap),('stile',post),('cross',block(-.52,.38,5.12,5.25,-.07,.07)),
                ('fore',block(-.07,.07,5.39,5.52,-.55,.55))]:
        x,y,z = m.vertices.T
        a = (y==5.25)&(x<=.38)&(abs(z)<=.07)
        y[a] -= draft*x[a]
        b = (y==5.52)&(abs(x)<=.07)
        y[b] -= draft*z[b]
        yield r,m


SITES = [(x,z) for x in (-21,-7,7,21) for z in (-23,23)]+[(x,z) for x in (-26,26) for z in (-7,7)]
CORNERS = list(product((-1,1),repeat=2))


def carriage():
    for s,t in CORNERS:
        yield from place(guide(),s*2.75,t*2,2 if s>0 else 0)
        yield 'wheel',sleeve(.45,.18,.9).apply_translation([s*3.8,.9,t*2])
    for s in (-1,1):
        yield 'axletree',sleeve(8.2,.05,.18).apply_translation([0,.9,s*2])
        yield 'bolster',block(-3.55,3.55,1.08,1.8,s*2-.35,s*2+.35)
    for i in range(40):
        yield 'board',block(i*.2-4,i*.2-3.8,1.8,2,-4,4)
    for turn in range(4):
        yield from place(curtain(),0,0,turn)


def curtain():
    yield 'sill',block(-3.8,3.5,4.3,4.52,-3.8,-3.5)
    yield "pole",block(-3.78,-3.52,2,4.3,-3.78,-3.52)
    for j,x in enumerate(np.linspace(-3.28,3.28,15)):
        yield 'silk' if j%2 else 'indigo',block(x-.218,x+.218,2.5,4.3,-3.68,-3.62)
        for h in (2.62,4.1):
            yield 'gold',block(x-.218,x+.218,h,h+.08,-3.71,-3.68)


def tower():
    for s,t in CORNERS:
        x,z = 2*s,2*t
        yield 'runner',block(x-.18,x+.18,2,6,z-.18,z+.18)
        yield 'pillar',block(x-.18,x+.18,6.26,10,z-.18,z+.18)
        yield from tokyo(x,10,z,t)
    yield 'stage',block(-3,3,6,6.26,-3,3)
    for s in (-1,1):
        yield 'plate',block(-3,3,10.64,10.94,s*2-.2,s*2+.2)
        for j in range(29):
            x = (j-14)*.2
            yield 'renji',block(x-.03,x+.03,6.26,7,s*2.8-.04,s*2.8+.04)
        yield 'gold',block(-2.9,2.9,7,7.1,s*2.8-.08,s*2.8+.08)
    yield from sori(4,3.8,3.76,2.4,10.49,9)
    yield 'ridge',block(-.6,.6,12.89,13.3,-.14,.14)


def warrior():
    yield 'pivot',block(-.34,.34,6.26,6.48,-.34,.34)
    for s in (-1,1):
        yield 'boot',block(.19*s-.12,.19*s+.12,6.48,7.2,-.13,.13)
        yield 'silk',block(.69*s-.28,.69*s+.28,7.54,7.95,-.18,.18)
        for j in range(7):
            w = .56-.025*j
            yield 'indigo',block(-w,w,7+j*.14,7.14+j*.14,.215*s-.035,.215*s+.035)
    yield 'body',block(-.41,.41,7,8,-.18,.18)
    yield 'mask',block(-.25,.25,8,8.55,-.24,.24)
    for s in (-1,1):
        yield 'eye',block(s*.12-.065,s*.12+.065,8.27,8.32,-.26,-.24)
    for j in range(5):
        w = .42-j*.065
        yield 'gold',block(-w,w,8.55+j*.08,8.63+j*.08,-w,w)
    yield 'gold',block(.72,1.08,7.95,8.04,-.12,.12)
    yield 'blade',block(.84,.96,8.04,9.68,-.04,.04)


def moving():
    for x,z in SITES:
        yield from place(tower(),x,z)
        yield from place(warrior(),x,z)


def members():
    yield 'court',block(-34,34,-.5,0,-31,31)
    yield from keep()
    for x,z in SITES:
        yield from place(carriage(),x,z)
    yield from moving()
