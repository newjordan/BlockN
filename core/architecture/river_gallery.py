"""Eltz river walk: retaining arcade, vaulted belvedere and quay stair."""
from collections import Counter
from .grammar import Bounds, paved_below
from .historic import Voids


CAP_STONES = (4, 3, 2, 2, 1)


def gallery(c, X, Y, N):
    def h(y):
        return Y(y-8.8)

    def flags(role, a, b, z0, z1, low, high, **tags):
        c.slab(role, X(a), X(b), N(-z1), N(-z0), h(low), h(high), **tags)

    # Recesses in the outer leaf of a battered retaining spine; set the
    # spring lines of the two arcades out from the same six pier axes.
    for i in range(4):
        c.run('curtain', 'z', N(-14), X(18.5+i), N(20), 0, h(8.4), X(1), grade='concept')
    for tier, x, thick, bottom, sill, spring, top in [
            ('foot', 22.5, 1, 0, 1, 5.8, 8.4), ('east', 22.6, .8, 8.8, 9.65, 11.32, 13.6),
            ('west', 18.4, .8, 8.8, 9.65, 11.32, 13.6)]:
        if tier != 'foot':
            top = 13.05
        holes = Voids(h(bottom))
        for j in range(5):
            holes.arch(N(8-4*j), min(N(1.32), h(1.5)), h(sill), h(spring),
                       min(N(.31), h(.36)), f'{tier}:{j}', 'firebrick')
        c.run('hall', 'z', N(-14), X(x), N(20), h(bottom), h(top), X(thick), holes, river=True)
    for j in range(6):
        z = 4+4*j
        for k, (lo, hi, reach) in enumerate([(0, 2, 3.6), (2, 5, 2.8), (5, 8.4, 2),
                                              (8.4, 11, 1.2), (11, 13.6, .65)]):
            c.run('curtain', 'x', X(23+reach/2), N(-z), X(reach), h(lo), h(hi-.25), N(1))
            count = CAP_STONES[k]
            for m in range(count):
                dx = (reach+.12)/count
                c.member('dress', X(23+m*dx), X(23+(m+1)*dx), h(hi-.25), h(hi),
                         N(-z-.54), N(-z+.54), offset_cap=(j,k,m))
    flags('pavement', 18, 23, 4, 24, 8.4, 8.8)
    # Transverse shuttering moves one metre per ring. The red ribs mark
    # the buttress stations, the narrow northern light closes the vista.
    for i in range(20):
        if 4 <= i < 8:
            flags('dress', 18, 23, 4+i, 5+i, 13.05, 13.38, lintel=i)
            continue
        for x in (18,22.2):
            flags('hall', x, x+.8, 4+i, 5+i, 13.05, 13.6)
        light = i == 0
        holes = Voids(h(8.8 if light else 13.6))
        holes.arch(0, min(X(.7 if light else 1.7), h(1.8)), h(9.6 if light else 13.6),
                   h(12 if light else 13.7), min(X(.32), h(.35)), f'walk:{i}',
                   'firebrick' if i%4 == 0 or i == 19 else 'limestone')
        if light:
            c.run('hall', 'x', X(20.5), N(-4.5), X(3.4), h(8.8), h(13.6), N(1), holes, river=True)
            holes = Voids(h(13.6))
            holes.arch(0, min(X(1.7), h(1.8)), h(13.6), h(13.7), min(X(.32), h(.35)),
                       'walk:head', 'firebrick')
        c.run('hall', 'x', X(20.5), N(-4.5-i), X(5), h(13.6), h(16), N(1), holes, river=True)
    for a,b in [(3.8,8),(12,24.2)]:
        flags('cornice', 17.8, 23.3, a,b, 16, 16.32)
    for x in (18, 22.5):
        for a,b in [(4,8),(12,24)]:
            c.run('dress', 'z', N(-(a+b)/2), X(x+.25), N(b-a), h(16.32), h(17), X(.5))
        for j in range(13):
            if 3 <= j <= 4:
                continue
            flags('hall', x, x+.5, 4+1.6*j, 4.8+1.6*j, 17, 17.78)

    # The quay turns twice to reach the toe without crossing the flues.
    flags('basalt', 13, 18, 32, 42, 0, .7)
    flags('basalt', 18, 23, 39, 42, 0, .7)
    for i in range(45):
        z, y = 39-i/3, .7+.18*(i+1)
        c.run('curtain', 'x', X(20.5), N(-z+1/6), X(5), 0, h(y-.28), N(1/3), grade='concept')
        for j, (a,b) in enumerate(((18,18.5),(18.5,19.5),(19.5,20.5),(20.5,21.5),(21.5,22.5),(22.5,23))):
            c.member('dress' if j in (0,5) else 'stair', X(a), X(b), h(y-.28),
                     h(y+.85 if j in (0,5) else y), N(-z), N(-z+1/3), river_step=(i,j))


def intact(parts):
    keys = Counter(p.parameters['opening_id'] for p in parts
                   if p.parameters.get('river') and p.parameters.get('keystone'))
    expected = {'walk:head'} | {f'{name}:{i}' for name, n in [('east',5), ('west',5),
                               ('foot',5), ('walk',20)] for i in range(n)}
    expected -= {f'walk:{i}' for i in range(4,8)}
    if {p.parameters.get('lintel') for p in parts if 'lintel' in p.parameters} != set(range(4,8)):
        return False
    caps = Counter(tuple(p.parameters['offset_cap']) for p in parts if 'offset_cap' in p.parameters)
    steps = Counter(tuple(p.parameters['river_step']) for p in parts if 'river_step' in p.parameters)
    return (keys == Counter(expected)
            and caps == Counter((j,k,m) for j in range(6) for k,n in enumerate(CAP_STONES) for m in range(n))
            and steps == Counter((i,j) for i in range(45) for j in range(6)))


def passage(boxes):
    local = [b for b in boxes if b.high[0] > 10 and b.high[2] > 5]
    lanes = [Bounds((10,.7,33),(16,2.8,34)), Bounds((15,.7,33),(16,2.8,41)),
             Bounds((15,.7,40),(21,2.8,41)), Bounds((20,.7,39),(21,2.8,41)),
             Bounds((20,8.8,5),(21,10.9,24))]
    for i in range(45):
        z, y = 39-i/3, .7+.18*(i+1)
        lanes.append(Bounds((20,y,z-1/3),(21,y+2.1,z)))
    return all(paved_below(lane, local) and not any(lane.intersects(b) for b in local)
               for lane in lanes)
