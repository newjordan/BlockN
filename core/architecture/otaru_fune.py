"""Otaru Fune — imagined snow harbour and kitamaebune loading fleet. Y up, metres."""
import numpy as np
from .bonsho import rod
from .garan import place
from .kigumi import sori, tokyo
from .mino import sleeve
from .woolhall import block, cut_stock

AXES = [(x,6,0) for x in (-39,-13,13,39)]


def pedestal(taper=.04):
    """Through-key beds a pierced hinoki thrust table on the pile head."""
    for role,a in [('pile',.65),('table',1.45)]:
        outer = role=='table'
        xs = [-a,-.65,.65,a] if outer else [-a,a]
        zs = [-a,-.65,-.14,.14,.65,a] if outer else [-a,-.14,.14,a]
        def keep(i,j,k):
            if outer and i==1 and 1<=k<=3:
                return False
            return not (j==1 and k==len(zs)//2-1)
        m = cut_stock(xs,[-1 if outer else -7,-.65,-.35,0],zs,keep)
        x,y,z = m.vertices.T
        mask = y==-.35
        y[mask] += taper*x[mask]
        yield role,m
    m = block(-1.75,1.75,-.65,-.35,-.14,.14)
    x,y,z = m.vertices.T
    mask = y==-.35
    y[mask] += taper*x[mask]
    yield 'kusabi',m
    yield 'pivot',rod([0,0,0],[0,1.2,0],.54)


def crane():
    m = sleeve(1.2,.55,1.18)
    m.vertices[:] = m.vertices[:,[2,0,1]]
    yield 'race',m.apply_translation([0,.6,0])
    yield 'king',block(-.5,.5,1.2,13,-.5,.5)
    for s in (-1,1):
        x = s*.54
        yield 'boom',rod([x,1.4,0],[x,8,-10],.24)
        yield 'stay',rod([x,12,0],[x,8,-10],.085)
        yield 'heel',rod([x,1.4,0],[x,5,4],.24)
        yield 'guy',rod([x,12,0],[x,5,4],.1)
        for j in range(10):
            t = j/10
            yield 'web',rod([x,1.4+6.6*t,-10*t],[x,12-4*(t+.1),-10*t-1],.075)
            yield 'web',rod([x,12-4*t,-10*t],[x,1.4+6.6*t,-10*t],.075)
    for j in range(1,11):
        yield 'tie',rod([-.54,1.4+.66*j,-j],[.54,1.4+.66*j,-j],.11)
    yield 'ballast',block(-1,1,3.2,5,3,4.5)
    yield 'gold',rod([0,13,0],[0,13.6,0],.4)
    yield 'line',rod([0,8,-10],[0,-2,-10],.047)
    for s in (-1,1):
        for t in (-1,1):
            yield 'sling',rod([0,-2,-10],[s,-3,-10+t],.04)
    for j in range(10):
        yield 'cargo',block(-1,1,-5+.2*j,-4.805+.2*j,-11,-9)
    for x in (-.75,.75):
        yield 'strap',block(x-.06,x+.06,-5,-3,-11.02,-8.98)


def fleet():
    for axis in AXES:
        for r,m in crane():
            yield r,m.apply_translation(axis)


def vessel():
    # Plank ends sweep inward and upward as they approach the stems.
    for j in range(80):
        u = -11+.275*j
        def sheer(m):
            x,y,z = m.vertices.T
            z *= 1-.95*(x/11)**4
            y += 2*(x/11)**6
            return m
        yield 'bottom',sheer(block(u,u+.275,-2.16,-2,-1.89,1.89))
        yield 'deck',sheer(block(u,u+.275,.78,1,-3,3))
        for s in (-1,1):
            for k in range(12):
                m = block(u,u+.275,-2+.3*k,-1.7+.3*k,-.09,.09)
                x,y,z = m.vertices.T
                z += s*(2.6+.4*y)
                yield 'gunwale' if k==11 else 'hull',sheer(m)
    for x in (-7,7):
        yield 'spar',rod([x,1,0],[x,10,0],.17)
        for h in (5,9.48):
            yield "yard",rod([x-2.2,h,-.2],[x+2.2,h,-.2],.08)
        for j in range(14):
            y = 5+.32*j
            yield 'sun' if 5<=j<=8 else 'sail',block(x-2,x+2,y,y+.31,-.29,-.19)
        for s in (-1,1):
            yield 'stay',rod([x,10,0],[x+s*2,1.6,0],.04)


def exchange(levels):
    for level in range(levels):
        y = 6*level
        for j in range(48):
            z = -7.2+.3*j
            for a,b in ([(-10,-3),(3,10)] if y and 11<=j<17 else [(-10,10)]):
                yield 'board',block(a,b,y-.2,y,z,z+.3)
        for x in range(-9,10,3):
            for s in (-1,1):
                yield 'post',block(x-.24,x+.24,y,y+4.96,s*6-.24,s*6+.24)
                yield from tokyo(x,y+4.96,s*6,s)
                if x<9:
                    yield 'amber',block(x+.24,x+2.76,y+2,y+4.8,s*6-.04,s*6+.04)
                    for j in range(11):
                        u = x+.3+.24*j
                        yield 'renji',block(u-.04,u+.04,y+2,y+4.96,s*6-.09,s*6+.09)
            if x==0 and level<levels-1:
                for a,b in [(-7,-3.9),(-2.1,7)]:
                    yield 'tie',block(-.2,.2,y+5.6,y+5.8,a,b)
            else:
                yield 'tie',block(x-.2,x+.2,y+5.6,y+5.8,-7,7)
        for s in (-1,1):
            yield 'rail',block(-10,10,y+1,y+1.2,s*7-.09,s*7+.09)
            for j in range(80):
                u = -10+.25*j
                yield 'baluster',block(u,u+.1,y,y+1,s*7-.06,s*7+.06)
        top = level==levels-1
        for role,m in sori(12,9,8.7 if top else 2.4,6 if top else 1.4,y+5,18 if top else 6):
            yield ('snow' if role=='kawara' else role),m
        if top:
            yield 'ridge',block(-3.5,3.5,y+10.8,y+11.5,-.36,.36)
        else:
            for k in range(25):
                u = -3+.24*k
                yield 'tread',block(u,u+.24,y+.24*k+.14,y+.24*k+.24,-3.9,-2.1)
            for z in (-3.9,-2.1):
                yield 'stringer',rod([-3,y,z],[3,y+6,z],.13)


def members():
    yield 'sea',block(-54,54,-2.3,-1.8,-16,-4)
    for i,(x,h,z) in enumerate(AXES):
        yield from place(exchange((2,4,4,2)[i]),x,15)
        yield from place(vessel(),x,-10)
        for r,m in pedestal():
            yield r,m.apply_translation([x,h,z])
        for s in (-1,1):
            for t in (-1,1):
                yield 'brace',rod([x+3*s,0,3*t],[x+.65*s,5,.65*t],.23)
        for j in range(104):
            u = x-13+.25*j
            runs = [(-4,-.65),(.65,23)] if abs(u+.125-x)<.65 else [(-4,23)]
            for a,b in runs:
                yield 'pier',block(u,u+.25,-.24,0,a,b)
        for u in range(-12,13,3):
            yield 'pilecap',block(x+u-.3,x+u+.3,-.65,-.24,-4,23)
            for v in range(-3,23,5):
                yield 'stilt',rod([x+u,-3,v],[x+u,-.65,v],.32)
    yield from fleet()
