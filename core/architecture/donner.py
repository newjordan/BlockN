"""Donner: three superposed gun decks beyond the riding school's six tunnels."""
from math import pi

import trimesh

from .grammar import Bounds
from .historic import Voids, sector_mesh
from .panzerhof import check_routes


LEVELS = (0, 6, 12)
BAYS = range(134, 178, 8)


def battery(c, X, scale_y, N, roof):
    # The first course of flags sits on grade beyond the six tunnel mouths.
    def Y(h):
        return scale_y(h+.4)

    def deck(a, b, z, end, h):
        c.slab('pavement', X(a), X(b), N(-end), N(-z), Y(h-.4), Y(h))

    deck(130, 178, 139, 157, 0)
    for h in LEVELS:
        # The listening passage runs across all six magazines. Its springers
        # sit on the two door arcades rather than sealing the tunnels behind.
        for i in range(32):
            v = Voids(Y(h))
            v.arch(0, min(N(2.5), scale_y(2.76)), Y(h), Y(h+2.3), N(.36), f'ear:{h}:{i}', 'rib')
            c.run('curtain', 'z', N(-142.5), X(130.75+1.5*i), N(5), Y(h), Y(h+5.6), X(1.5), v, thunder=True)
        for j in range(13):
            z = 139.5 if not j else 144.5+j
            v = Voids(Y(h))
            for x in BAYS:
                port = j >= 10
                radius = (1.36, .83, 1.17)[j-10] if port else 1.48 if j < 2 else 2.82
                v.arch(X(x-154), min(X(radius), scale_y(3.02)), Y(h+.86 if port else h),
                       Y(h+2.12 if port else h+2.18), X(.36), f'gun:{h}:{j}:{x}',
                       'web' if 2 <= j < 10 and j%3 else 'rib')
            c.run('hall', 'x', X(154), N(-z), X(48), Y(h), Y(h+5.6), N(1), v, thunder=True)
        deck(130, 178, 139, 157, h+6)
        for x in BAYS:
            for dx in (-.62, .62):
                c.run('gate', 'z', N(-152), X(x+dx), N(3.6), Y(h), Y(h+1.36), X(.36))
            deck(x-.88, x+.88, 150.2, 153.8, h+1.76)
            for k, (z, length, radius) in enumerate(((154, 7.6, .23), (150.5, .6, .39), (157.6, .4, .34))):
                tube = trimesh.creation.annulus(r_min=X(.15), r_max=X(radius), height=N(length), sections=20)
                tube.apply_translation([X(x), Y(h+1.98), N(-z)])
                c.mesh('cannon', tube, donner=('tube', h, x, k))
    for z in (139.4, 156.6):
        c.run('dress', 'x', X(154), N(-z), X(48), Y(18), Y(18.6), N(.8))
        for i in range(24):
            c.run('curtain', 'x', X(131+2*i), N(-z), X(1.2), Y(18.6), Y(19.6), N(.8))

    for s in (-1, 1):
        def side(d):
            return 154+s*(24+d)

        def landing(a, b, h):
            deck(*sorted((side(a), side(b))), 139, 145, h)

        # A returning stair reaches every loading door and the parapet walk.
        for h in (*LEVELS, 18):
            landing(0, 4, h)
            if h in LEVELS:
                deck(*sorted((side(.88), side(3.12))), 138.2, 139, h)
            if h == 18:
                break
            landing(10, 13, h+3)
            for i in range(30):
                d = 4+.4*(i if i < 15 else 29-i)
                z = 139 if i < 15 else 142
                a,b = sorted((side(d), side(d+.4)))
                top = h+.2*(i+1)
                c.member('stair', X(a), X(b), Y(top-.52), Y(top), N(-z-3), N(-z), donner=('rise', s, h, i))
        for z in (138.6, 145.4):
            v = Voids(0)
            for h in LEVELS:
                for d in (2, 7, 11):
                    door = d == 2 and z < 140
                    v.arch(X(s*(d-6.5)), X(1.12 if door else .64), Y(h if door else h+2),
                           Y(h+3.3), X(.3), f'watch:{s}:{z}:{h}:{d}', 'rib')
            c.run('tower', 'x', X(side(6.5)), N(-z), X(13), 0, Y(21), N(.8), v, thunder=True)
        c.run('tower', 'z', N(-142), X(side(13.4)), N(7.6), 0, Y(21), X(.8))
        roof(*sorted((side(0), side(13.8))), -145.8, -138.2, 21.4, 30.4, hip=.32)

        # The lift's helical shelves share a spindle, one revolution per deck.
        # Each wedge rises on both edges so adjacent flights meet without risers.
        cx = side(2)
        deck(*sorted((side(0), side(4))), 134, 138.2, 0)
        for d in (.2, 3.8):
            c.run('tower', 'z', N(-136.1), X(side(d)), N(4.2), 0, Y(16), X(.4))
        c.run('tower', 'x', X(cx), N(-134.2), X(3.2), 0, Y(16), N(.4))
        c.lathe('cannon', X(cx), N(-136.25), [(0, X(.32)), (Y(16), X(.32))], sides=16)
        for i in range(72):
            a = -pi/2+i*pi/18
            y = i/6
            mesh = sector_mesh(cx, -136.25, .31, 1.56, a, a+pi/18, y, y+.18)
            for k in range(len(mesh.vertices)):
                mesh.vertices[k,1] += ((k//2)%3)/12
            mesh.apply_scale([X(1), scale_y(1), N(1)])
            mesh.apply_translation([0, Y(0), 0])
            c.mesh('stair', mesh, donner=('screw', s, i))
        deck(*sorted((side(0), side(4))), 134, 138.2, 16.4)


def intact(parts):
    keys, units = set(), set()
    for p in parts:
        q = p.parameters
        if q.get('thunder') and q.get('keystone'):
            keys.add(q['opening_id'])
        if 'donner' in q:
            units.add(q['donner'])
    sides = (-1, 1)
    return (keys == {f'ear:{h}:{i}' for h in LEVELS for i in range(32)} |
            {f'gun:{h}:{j}:{x}' for h in LEVELS for j in range(13) for x in BAYS} |
            {f'watch:{s}:{z}:{h}:{d}' for s in sides for z in (138.6,145.4) for h in LEVELS for d in (2,7,11)} and
            units == {('tube',h,x,k) for h in LEVELS for x in BAYS for k in range(3)} |
            {('screw',s,i) for s in sides for i in range(72)} |
            {('rise',s,h,i) for s in sides for h in LEVELS for i in range(30)})


def routes():
    def lane(a,b,h,z,d):
        return Bounds((min(a,b),h+.4,z),(max(a,b),h+.4+2.1,d))
    for h in (*LEVELS,18):
        yield lane(126,182,h,141.6,143.4)
        if h == 18:
            break
        for x in BAYS:
            yield lane(x-.8,x+.8,h,139,150)
            yield lane(x+1.1,x+2.1,h,148,153.8)
        for s in (-1,1):
            def edge(d):
                return 154+s*(24+d)
            yield lane(edge(1.3),edge(2.7),h,138.2,144)
            yield lane(edge(.4),edge(4),h,140,144)
            yield lane(edge(10),edge(12),h+3,140,144)
            for i in range(30):
                d = 4+.4*(i if i < 15 else 29-i)
                z = 140 if i < 15 else 142.6
                yield lane(edge(d),edge(d+.4),h+.2*(i+1),z,z+1.4)
            yield lane(edge(.4),edge(4),h+6,142.6,144)


def faults(boxes):
    yield from check_routes([b for b in boxes if b.high[2]>137 and b.high[0]>116], routes)
