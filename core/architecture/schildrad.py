"""Schildrad: harness nave over two proof galleries at Donner's east parapet."""
from math import tau
import trimesh

from .grammar import Bounds
from .historic import Voids, oriented_profile
from .panzerhof import check_routes


BAYS = range(181, 226, 6)
ROWS = (151.5, 155, 165, 168.5)


def hall(c, X, Y, N, roof):
    def deck(a, b, z, d, h):
        c.slab('pavement', X(a), X(b), N(-d), N(-z), Y(h-.4), Y(h))

    # Transverse diaphragms carry the long arcades above the two ranges.
    c.core(X(178), X(226), 0, Y(2), N(-169), N(-147), role='curtain')
    deck(178, 226, 151, 169, 2.4)
    deck(216, 226, 147, 151, 2.4)
    deck(178, 226, 151, 169, 18.4)
    for x in range(184, 221, 3):
        v = Voids(Y(2.4))
        for z in (156, 164):
            v.arch(N(160-z), min(N(3.1), Y(6)), Y(2.4), Y(13), N(.46), f'proof:{x}:{z}', 'rib')
        c.run('hall', 'z', N(-160), X(x), N(16), Y(2.4), Y(18), X(1), v, proof_key=True)
    for x in (178.5, 225.5):
        v = Voids(Y(2.4))
        for z in (156, 160, 164):
            v.arch(N(160-z), N(1.25), Y(18.4 if x == 225.5 and z == 160 else 21), Y(28), N(.36), f'east:{x}:{z}', 'rib')
        c.run('tower', 'z', N(-160), X(x), N(16), Y(2.4), Y(32), X(1), v, proof_key=True)
    for z in ROWS:
        outer = z in (151.5, 168.5)
        base = 2.4 if outer else 18.4
        v = Voids(Y(base))
        for x in BAYS:
            if outer:
                door = z == 151.5 and x == 223
                v.arch(X(x-202), X(1.6 if door else .65), Y(2.4 if door else 10), Y(14),
                       X(.38), f'slit:{z}:{x}', 'rib')
            sill = 20 if z == 168.5 else 18.4
            v.arch(X(x-202), min(X(2.36), Y(4.8)), Y(sill), Y(26), X(.4), f'nave:{z}:{x}', 'rib')
        c.run('hall' if outer else 'dress', 'x', X(202), N(-z), X(48), Y(base), Y(32),
              N(1 if outer else .72), v, proof_key=True)
    roof(178, 226, -169, -151, 32, 44, hip=.16)
    for x in range(178, 227, 6):
        for h, depth in ((0, 3), (10, 2), (20, 1)):
            c.run('tower', 'z', N(-169-depth/2), X(x), N(depth), Y(h), Y(h+10), X(1.4))
        c.lathe('pinnacle', X(x), N(-169.5), [(Y(30), X(.72)), (Y(34), X(.06))])

    # The parapet landing branches into the nave and the descending range stair.
    c.core(X(178), X(184), Y(2), Y(18), N(-151), N(-147), role='tower')
    deck(178, 184, 147, 151, 18.4)
    for i in range(80):
        x, h = 184+.4*i, 18.2-.2*i
        if i < 79:
            c.core(X(x), X(x+.4), Y(2), Y(h-.4), N(-151), N(-147), role='tower')
        for z in (147,149):
            c.member('stair', X(x), X(x+.4), Y(h-.4), Y(h), N(-z-2), N(-z), wheel=('rise', i, z))
    c.run('tower', 'x', X(202), N(-146.5), X(48), 0, Y(20), N(1))
    c.run('tower', 'z', N(-149), X(225.5), N(4), Y(2.4), Y(20), X(1))
    # Concentric enamel targets and stepped harness stands.
    for z in (156, 164):
        for j in range(5):
            disc = trimesh.creation.cylinder(1.15-.23*j, .13, sections=24)
            disc.apply_transform(trimesh.transformations.rotation_matrix(tau/4, [0,1,0]))
            disc.apply_scale([X(1), Y(1), N(1)])
            disc.apply_translation([X(179.06+.13*j), Y(4.2), N(-z)])
            c.mesh('gate' if j%2 else 'dress', disc, wheel=('target',z,j))
    for x in BAYS:
        for z in (153.5, 166.5):
            if x == 181:
                continue
            c.lathe('dress', X(x), N(-z), [(Y(18.4), X(.86)), (Y(19), X(.68))])
            for dx in (-.26,.26):
                c.lathe('press_iron', X(x+dx), N(-z), [(Y(19),X(.2)), (Y(20.3),X(.24))])
            c.lathe('cannon', X(x), N(-z), [(Y(20.3), X(.45)), (Y(21.3), X(.74)),
                    (Y(21.6), X(.29)), (Y(22), X(.39)), (Y(22.45), X(.04))])

    # Model the turntable in local coordinates before scaling the reflected plan.
    c.ring('dress', X(202), N(-160), X(3), X(.7), Y(18.4), Y(19), top_radius=X(2.7))
    c.slab('dress', X(200), X(204), N(-162), N(-158), Y(18.4), Y(19))
    c.lathe('press_iron', X(202), N(-160), [(Y(19), X(.34)), (Y(27), X(.34))])
    for j in range(12):
        def mount(role, kind, mesh):
            mesh.apply_transform(trimesh.transformations.rotation_matrix(j*tau/12, [0,1,0]))
            mesh.apply_scale([X(1), Y(1), N(1)])
            mesh.apply_translation([X(202), Y(22.6), N(-160)])
            c.mesh(role, mesh, wheel=(kind,j))
        outline = [(-.67,1.35),(.67,1.35),(.59,-.53),(0,-1.35),(-.59,-.53)]
        mount('gate' if j%2 else 'roof', 'shield', oriented_profile(outline,.14,'x',0,3.6))
        for kind, size, pos in [('spoke',(.22,.3,3.54),(0,0,1.77)),
                                ('pale',(.23,2.15,.13),(0,.12,3.72)),
                                ('bar',(1.28,.22,.13),(0,.49,3.73))]:
            mount('pinnacle', kind, trimesh.creation.box(size).apply_translation(pos))


def intact(parts):
    keys, units = set(), set()
    for p in parts:
        q = p.parameters
        if q.get('proof_key') and q.get('keystone'):
            keys.add(q['opening_id'])
        if 'wheel' in q:
            units.add(q['wheel'])
    return (keys == {f'proof:{x}:{z}' for x in range(184,221,3) for z in (156,164)} |
            {f'east:{x}:{z}' for x in (178.5,225.5) for z in (156,160,164)} |
            {f'slit:{z}:{x}' for z in ROWS[::3] for x in BAYS} |
            {f'nave:{z}:{x}' for z in ROWS for x in BAYS} and
            units == {('rise',i,z) for i in range(80) for z in (147,149)} |
            {('target',z,j) for z in (156,164) for j in range(5)} |
            {(k,j) for k in ('shield','spoke','pale','bar') for j in range(12)})


def routes():
    def lane(a,b,z,d,h=18.4):
        return Bounds((a,h,z),(b,h+2.2,d))
    yield lane(176,184,148,150)
    yield lane(180,182,149,164)
    for z in (155.5,163.1):
        yield lane(181,224,z,z+1.4)
    yield lane(222,224,156,164)
    for i in range(80):
        x = 184+.4*i
        yield lane(x,x+.4,148,150,18.2-.2*i)
    yield lane(216,224,148,150,2.4)
    yield lane(222,224,149,165,2.4)
    for z in (156,164):
        yield lane(180,224,z-1,z+1,2.4)


def faults(boxes):
    yield from check_routes([b for b in boxes if b.high[0]>176 and b.high[2]>147], routes)
