"""Imagined pilgrims' chapel on the western shoulder of the Swabian bridge."""
import math

from .grammar import Bounds, paved_below
from .historic import Voids, hull, oriented_profile


def chapel(c, X, Y, N, roof):
    # Local transverse offsets from the processional axis, north positive.
    Z = lambda t: N(t-47.5)
    for j in range(17):
        c.run('curtain','z',Z(0),X(-1.5+j),N(8.6),0,Y(13.6),X(1),grade='concept')
    c.slab('pavement',X(-2),X(15),Z(-4.3),Z(4.3),Y(13.6),Y(14))
    for s in (-1,1):
        lights = Voids(Y(14))
        for i in range(4):
            lights.arch(X(4*i-6),min(X(1),Y(1.25)),Y(18.6),Y(21.4),X(.27),f'pilgrim:{s}:{i}','rib')
        c.run('hall','x',X(6),Z(s*4),X(16),Y(14),Y(23.4),N(.6),lights,pilgrim=True)
        for x in range(-2,15,4):
            for i in range(3):
                c.run('dress','z',Z(s*(4.8-.1*i)),X(x),N(1.2-.2*i),0 if not i else Y(14+3*i),
                      Y(17+3*i),X(.76-.1*i),grade='concept')
            c.lathe('dress',X(x),Z(s*4.6),[(Y(23),X(.4)),(Y(25),X(.04))],sides=8,course=.45)
    gate = Voids(Y(14))
    gate.arch(0,N(1.26),Y(14),Y(16.2),N(.32),'pilgrim:door','rib')
    gate.arch(0,min(N(1.55),Y(1.8)),Y(19),Y(20.8),N(.32),'pilgrim:rose','rib')
    c.run('hall','z',Z(0),X(14.5),N(8.6),Y(14),Y(23.4),X(1),gate,pilgrim=True)
    roof(-2,15,-51.8,-43.2,23.35,30.6)
    # Deep transverse orders at every buttress pair, thin web beds between.
    for j in range(33):
        rib = j%8 == 0
        for i in range(21):
            poly = []
            for k,o in ((i,0),(i,1),(i+1,1),(i+1,0)):
                a = math.pi*k/21
                r = 4.27 if o else 3.52 if rib else 3.75
                poly.append((N(r*math.cos(a)),Y(22.9+r*math.sin(a))))
            c.mesh('rib' if rib else 'web',oriented_profile(poly,X(.5),'z',Z(0),X(-2+j*.5)),
                   chapel_bed=(j,i))
    # Seven planar facets, built up from the ravine and turned into a conch.
    for j in range(7):
        angles = [math.pi*(.5+k/7) for k in (j,j+1)]
        def facet(role,profile,index):
            c.mesh(role,hull([(X(-2+r*math.cos(t)),Y(y),Z(r*math.sin(t)))
                              for t in angles for y,r in profile]),sanctuary=(j,index))
        for i in range(40):
            facet('curtain' if i<24 else 'hall',[(22.9*k/40,r) for k in (i,i+1)
                  for r in (3.75,4.27)],i)
        # Individual radial flags over masonry courses filling the foundation.
        for b in range(4):
            for i in range(14):
                facet('pavement' if i==13 else 'curtain',[(y,r) for y in (i,i+1)
                      for r in (b*.94,(b+1)*.94)],40+14*b+i)
        for i in range(10):
            facet('web' if j%2 else 'rib',[(22.9+r*math.sin(k*math.pi/20),r*math.cos(k*math.pi/20))
                  for k in (i,i+1) for r in (3.75,4.27)],96+i)
    for i in range(3):
        c.slab('rib' if i%2 else 'dress',X(-4.6),X(-2-.32*i),Z(-2),Z(2),Y(14+.16*i),Y(14.16+.16*i))
    # Organ loft on two arcades. The outer bay remains open for the stair.
    for x in (10.5,12.7):
        arcade = Voids(Y(14))
        arcade.arch(N(.8),min(N(1.25),Y(1.3)),Y(14),Y(16),N(.23),f'pilgrim:{x}','rib')
        c.run('dress','z',Z(-.8),X(x),N(6),Y(14),Y(17.65),X(.5),arcade,pilgrim=True)
    c.slab('web',X(10.25),X(14),Z(-3.75),Z(3.75),Y(17.65),Y(18))
    c.run('rib','z',Z(-.8),X(10.35),N(6),Y(18),Y(18.9),X(.2))
    for i in range(22):
        h = 4*(i+1)/22
        c.ashlar('stair',(X(2.725+.35*i),Y(14+h/2),Z(2.95)),(X(.35),Y(h),N(1.5)),loft_step=i)
    for i in range(21):
        h = 21.8-.37*min(i%10,10-i%10)
        c.drum('pinnacle',X(13.55),Z((i-10)*.23),Y(18),Y(h),X(.1),X(.09),sides=8)


def intact(parts):
    groups = {tag:set() for tag in ('chapel_bed','sanctuary','loft_step')}
    keys = set()
    for p in parts:
        q = p.parameters
        for tag,group in groups.items():
            if tag in q:
                group.add(tuple(q[tag]) if tag!='loft_step' else q[tag])
        if q.get('pilgrim') and q.get('keystone'):
            keys.add(q['opening_id'])
    return len(keys)==12 and [len(g) for g in groups.values()]==[693,742,22]


def route():
    yield Bounds((-1.8,14,47.05),(17,16.05,47.95))
    yield Bounds((1.5,14,44.2),(2.5,16.05,47.95))
    for i in range(22):
        y = 14+4*(i+1)/22
        yield Bounds((2.56+.35*i,y,44.15),(2.89+.35*i,y+2.05,44.95))
    yield Bounds((10.25,18,44.15),(11.9,20.05,44.95))
    yield Bounds((10.8,18,44.15),(11.9,20.05,48))


def clear(boxes):
    near = [b for b in boxes if b.high[2]>44 and b.high[1]>=13.99]
    return all(paved_below(f,near) and not any(f.intersects(b) for b in near) for f in route())
