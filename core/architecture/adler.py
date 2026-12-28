"""Adlerkapelle: dynastic cliff church entered from the battery crosswalk."""
from math import cos, sin, pi

import numpy as np

from .grammar import Bounds, TOL, paved_below
from .historic import Voids, hull, oriented_profile


LEVELS = (1, 8, 15, 22)


def cliff_chapel(c, X, Y, N, roof):
    def deck(a, b, z, end, y, role='pavement'):
        c.slab(role, X(a), X(b), N(-end), N(-z), Y(y-.4), Y(y))

    # Twin barrel crypts. Leave the central procession aisle of each clear.
    deck(-18, 18, 106, 118, 1)
    c.core(X(-18), X(18), 0, Y(.6), N(-118), N(-106), role='curtain')
    for z in (109, 115):
        for i in range(24):
            v = Voids(Y(1))
            if i:
                v.arch(0, min(N(1.3 if i == 23 else 2.35), Y(2.6)), Y(1), Y(4.4),
                       N(.32), f'adler:{z}:{i}', 'rib' if i%4 == 3 else 'web')
            c.run('gate','z',N(-z),X(i-17.5),N(6),Y(1),Y(7.6),X(1),v,adler=True)
        for i in range(6):
            x = -15+3*i
            for s in (-1,1):
                n = -z+s*1.55
                c.ashlar('dress',(X(x),Y(1.45),N(n)),(X(2.24),Y(.9),N(.96)))
                c.member('roof',X(x-1.18),X(x+1.18),Y(1.9),Y(2.12),N(n-.54),N(n+.54),
                         adler_piece=('lid',z,i,s))
    deck(-18,6,106,118,8)

    # Six alternating cheek-supported flights, with the entrance beside, not
    # underneath, the rising stair. The same landing serves both royal boxes.
    for z in (107,109,111):
        c.run('hall','x',X(12),N(-z),X(8),Y(1),Y(23),N(.22))
    for j in range(6):
        y = 1+3.5*j
        z = 109 if j%2 else 107
        for i in range(20):
            x = 15.6-.4*i if j%2 else 8+.4*i
            h = y+.175*(i+1)
            c.member('stair',X(x),X(x+.4),Y(h-.42),Y(h),N(-z-2),N(-z),adler_piece=('rise',j,i))
        if j%2:
            deck(6,8,106,118,y+3.5)
        else:
            deck(16,18,106,111,y+3.5)
    for x in (8.2,11.5,15.5):
        c.run('hall','z',N(-114.5),X(x),N(7),Y(1),Y(7.6),X(.4))
    for z in (107,110.85):
        c.run('hall','x',X(17),N(-z),X(2),Y(1),Y(19),N(.22))
    deck(8,18,111,118,8)
    deck(18,20,108,116,8)
    c.core(X(18),X(20),0,Y(7.6),N(-116),N(-108),role='curtain')
    v = Voids(Y(1))
    v.arch(N(-1),N(1.44),Y(8),Y(11),N(.35),'adler:east','rib')
    c.run('tower','z',N(-112),X(18.4),N(12),0,Y(28),X(.8),v)
    for s in (-1,1):
        v = Voids(Y(1))
        for i in range(3):
            for j in range(3):
                v.arch(X(4*i-4),X(.8),Y(5+j*7),Y(8+j*7),X(.3),f'adler:tower:{s}:{i}:{j}','rib')
        c.run('tower','x',X(12),N(-112+s*5.7),X(12),0,Y(28),N(.6),v)
    roof(6,19,-118,-106,28,41,hip=.46)
    deck(6,18,106,118,27.9)

    # Three portal tiers and two superposed three-arch tribune fronts.
    for y in LEVELS[1:]:
        v = Voids(Y(y))
        v.arch(0,N(1.44),Y(y),Y(y+3),N(.35),f'adler:portal:{y}','rib')
        c.run('hall','z',N(-112),X(5.6),N(12),Y(y),Y(y+7),X(.8),v,adler=True)
        if y == 22:
            continue
        for x in (.4,3.6):
            v = Voids(Y(y))
            for k in (-1,0,1):
                v.arch(N(3.6*k),N(1.39),Y(y),Y(y+4.3),N(.34),f'adler:{x}:{y}:{k}','rib')
            c.run('dress','z',N(-112),X(x),N(10.8),Y(y),Y(y+6.6),X(.8),v,adler=True)
        deck(0,5.2,106.6,117.4,y+7)
        c.run('rib','z',N(-112),X(.18),N(10.8),Y(y+7),Y(y+8),X(.36))
    for s in (-1,1):
        v = Voids(Y(8))
        for i in range(6):
            for j in range(3):
                v.arch(X(-10+i*4),X(1.08),Y(9+7*j),Y(12.8+7*j),X(.32),f'adler:nave:{s}:{i}:{j}','rib')
        c.run('hall','x',X(-6),N(-112+s*5.7),X(24),Y(8),Y(29),N(.6),v)
        for x in range(-18,7,4):
            for i in range(4):
                c.run('curtain','z',N(-112+s*(7-.2*i)),X(x),N(2-.4*i),Y(i*7),Y(i*7+7),X(.88))
            c.lathe('dress',X(x),N(-112+s*6.4),[(Y(28),X(.5)),(Y(32),X(.04))],sides=8)
    roof(-18,6,-118,-106,29,39)
    for j in range(48):
        rib = j%8 == 0
        for i in range(23):
            poly = [(N(r*cos(k*pi/23)),Y(28+.76*r*sin(k*pi/23)))
                    for k in (i,i+1) for r in (5.26 if rib else 5.43,5.94)]
            c.mesh('rib' if rib else 'web',oriented_profile(poly[:2]+poly[2:][::-1],X(.5),'z',N(-112),X(j*.5-17.75)))

    # Five splayed lights: interpolate along each chord rather than around
    # the circle so jambs, glazing and the trapezoidal roof share one plane.
    for j in range(5):
        a,b = (pi*(.5+k/5) for k in (j,j+1))
        def panel(role, u, v, profile, **tags):
            c.mesh(role,hull([(X(-18+r*((1-t)*cos(a)+t*cos(b))),Y(h),
                               N(-112+r*((1-t)*sin(a)+t*sin(b))))
                              for r,h in profile for t in (u,v)]),**tags)
        for i in range(16):
            for k in range(5):
                for u,v in ((0,.5),(.5,1)):
                    panel("pavement" if i==15 else "curtain",u,v,
                          [(r*1.2,h*.5) for r in (k,k+1) for h in (i,i+1)])
        for i in range(42):
            light = 5 <= i < 37
            for u,v in ([(0,.22),(.78,1)] if light else [(0,.5),(.5,1)]):
                panel('dress' if light else 'hall',u,v,[(r,8+h*.5) for r in (5.4,6) for h in (i,i+1)])
        for k in range(8):
            for u,v in ((.22,.47),(.53,.78),(.47,.53)):
                panel('rib' if u==.47 else 'light',u,v,[(r,10.5+2*h) for r in (5.65,5.82) for h in (k,k+1)])
        for k in range(16):
            panel('roof',0,1,[(r*(1-h/16),29+10*h/16) for r in (5.6,6.25) for h in (k,k+1)],
                  adler_piece=('facet',j,k))
    for z in (111,113):
        c.lathe('rib',X(-19),N(-z),[(Y(9.2),X(.36)),(Y(10.2),X(.28))],sides=8)
    deck(-19.7,-18.3,110.45,113.55,10.6,'dress')
    for k in range(3):
        deck(-21,-17+k*.3,110,114,8.4+.4*k,'dress')


def intact(parts):
    keys, pieces = set(), set()
    for p in parts:
        q = p.parameters
        if q.get('adler') and q.get('keystone'):
            keys.add(q['opening_id'])
        if 'adler_piece' in q:
            pieces.add(q['adler_piece'])
    return (keys == {f'adler:{z}:{i}' for z in (109,115) for i in range(1,24)} |
            {f'adler:portal:{y}' for y in LEVELS[1:]} |
            {f'adler:{x}:{y}:{k}' for x in (.4,3.6) for y in (8,15) for k in (-1,0,1)}
            and pieces == {('rise',j,i) for j in range(6) for i in range(20)} |
            {('lid',z,i,s) for z in (109,115) for i in range(6) for s in (-1,1)} |
            {('facet',j,k) for j in range(5) for k in range(16)})


def routes():
    def lane(x,b,y,z,d):
        return Bounds((x,y,z),(b,y+2.32,d))
    yield lane(7,24,8,112.4,113.6)
    yield lane(-16,8,8,111.25,112.75)
    for y in (15,22):
        yield lane(.6,8,y,111.25,112.75)
    for z in (109,115):
        yield lane(-16,7.8,1,z-.75,z+.75)
    for y in LEVELS:
        yield lane(6.15,7.95,y,107.3,115.7)
    for j in range(6):
        if j%2 == 0:
            yield lane(16,17.8,4.5+3.5*j,107.3,110.7)
        for i in range(20):
            x = 15.6-.4*i if j%2 else 8+.4*i
            z = 109.25 if j%2 else 107.25
            yield lane(x,x+.4,1+j*3.5+.175*(i+1),z,z+1.5)


def faults(boxes):
    local = [b for b in boxes if b.high[2]>106 and b.low[0]<24 and b.low[2]<118]
    if not local:
        yield from routes()
        return
    low, high = np.array([(b.low,b.high) for b in local]).transpose(1,0,2)
    for lane in routes():
        mask = ((high[:,0] > lane.low[0]+TOL) & (low[:,0] < lane.high[0]-TOL) &
                (high[:,2] > lane.low[2]+TOL) & (low[:,2] < lane.high[2]-TOL))
        beds = np.flatnonzero(mask & (abs(high[:,1]-lane.low[1]) <= TOL))
        if (np.any(mask & (high[:,1] > lane.low[1]+TOL) & (low[:,1] < lane.high[1]-TOL))
                or not paved_below(lane,(local[i] for i in beds))):
            yield lane
