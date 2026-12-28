"""Speculative Eltz cookhouse on a southern river arcade. Heights from water datum."""
from .historic import Voids
from .grammar import Bounds, paved_below


def cookhouse(c, X, Y, N):
    H = lambda h: Y(h-8.8)
    c.PALETTE.update(firebrick=(152, 65, 43, 255), basalt=(66, 62, 61, 255),
                     limestone=(230, 204, 155, 255))

    def flags(role, a, b, front, back, lo, hi, **tags):
        while hi-lo > .65:
            c.slab(role, X(a), X(b), N(-back), N(-front), H(lo), H(lo+.55))
            lo += .55
        c.slab(role, X(a), X(b), N(-back), N(-front), H(lo), H(hi), **tags)

    def wall(axis, at, cross, length, lo, hi, thick, holes=None, role='hall', **tags):
        u, v = (X, N) if axis == 'x' else (N, X)
        c.run(role, axis, u(at), v(cross), u(length), H(lo), H(hi), v(thick), holes,
              kitchen=True, **tags)

    # Transverse ground arcade bears the long sides and intermediate sleeper walls.
    flags('basalt', -13, 13, 24, 37, 0, .7)
    flags('basalt', -8, 8, 22, 24, 0, .7)
    for row, z in enumerate((24.4, 26.8, 29.2, 31.6)):
        holes = Voids(H(.7))
        for j in range(5):
            holes.arch(X(4*j-8), min(X(1.38), H(1.45)-X(.07)), H(.7), H(2.15), X(.27),
                       f'wharf:{row}:{j}', 'dress')
        wall('x', 0, -z, 20, .7, 3.95, .8, holes, 'curtain')
    flags('pavement', -10, 10, 24, 32, 3.95, 4.3)
    for side, z in enumerate((24.4, 31.6)):
        holes = Voids(H(4.3))
        for j in range(7):
            door = j == 3 and side == 1
            holes.arch(X(2.6*j-7.8), min(X(.96 if door else .58), H(1.39)-X(.24)), H(4.3 if door else 5.35),
                       H(6.48), X(.24), f'light:{side}:{j}', 'firebrick')
        wall('x', 0, -z, 18.8, 4.3, 7.9, .8, holes)
    for j in range(25):
        holes = Voids(H(7.9))
        r = min(N(3.2), H(3.2))
        holes.arch(0, r, H(7.9), H(7.95), min(N(.38), H(.38)), f'web:{j}',
                   'firebrick' if j % 4 == 0 else 'limestone')
        wall('z', -28, (j-12)*18.8/25, 8, 7.9, 11.7, 18.8/25, holes)
    flags('roof', -10, 10, 23.8, 32.2, 11.7, 12)

    for s in (-1, 1):
        # Chimney uses the end gable as its fourth leaf below the coping.
        mouth = Voids(H(4.3))
        mouth.arch(0, N(1.15), H(4.55), H(5.86), N(.35), f'oven:{s}', 'firebrick')
        wall('z', -28, s*9.7, 8, 4.3, 11.7, .6, mouth)
        a, b = sorted((10*s, 12.2*s))
        flags('curtain', a, b, 24, 32, .7, 4.3)
        flags('basalt', *sorted((8.55*s, 12.2*s)), 26.4, 29.6, 4.3, 4.55)
        wall('z', -28, s*12, 3.2, 4.55, 17, .4, role='firebrick')
        wall('z', -28, s*9.8, 3.2, 12, 17, .4, role='firebrick')
        for z in (26.6, 29.4):
            wall('x', 11*s, -z, 1.8, 4.55, 17, .4, role='firebrick')
        for h, d in ((12, .13), (16.6, .22), (17, .1)):
            c.slab('dress', X(11*s-1.4-d), X(11*s+1.4+d), N(-29.6-d), N(-26.4+d),
                   H(h), H(h+.24), cutouts=[(X(10.9*s-.9), X(10.9*s+.9), N(-29.2), N(-26.8))])
        # Paired dressing benches; clear central barrow lane.
        for z in (25.8, 30.2):
            for x in (2.5, 6.5):
                flags('dress', s*x-.24, s*x+.24, z-.4, z+.4, 4.3, 5.1)
            flags('limestone', 4.5*s-2.4, 4.5*s+2.4, z-.5, z+.5, 5.1, 5.28)

    flags('curtain', -1.6, 1.6, 32, 35, .7, 4)
    flags('dress', -1.6, 1.6, 32, 35, 4, 4.3)
    for s in (-1, 1):
        for k in range(20):
            a, b = sorted((s*(9.6-.4*k), s*(9.2-.4*k)))
            top = .7+.18*(k+1)
            flags('stair', a, b, 32, 35, .7, top, quay=s*(k+1))


def intact(parts):
    keys = {f'{kind}:{i}:{j}' for kind, rows, n in [('wharf', 4, 5), ('light', 2, 7)]
            for i in range(rows) for j in range(n)}
    keys |= {f'web:{j}' for j in range(25)} | {'oven:-1', 'oven:1'}
    return (keys == {p.parameters['opening_id'] for p in parts if p.parameters.get('kitchen')
                    and p.parameters.get('keystone')} and
            all(sum(p.parameters.get('quay') == s*k for p in parts) == 3
                for s in (-1, 1) for k in range(1, 21)))


def passage(boxes):
    boxes = [b for b in boxes if b.high[2] > 24]
    lanes = [Bounds((-.58, 4.3, 27.4), (.58, 6.35, 34)),
             Bounds((-8.5, 4.3, 27.4), (8.5, 6.35, 28.6)),
             Bounds((-1.6, 4.3, 33), (1.6, 6.35, 34))]
    for s in (-1, 1):
        lanes.append(Bounds((11*s-.55, 4.55, 27.3), (11*s+.55, 18, 28.7)))
        for k in range(21):
            a, b = sorted((s*(10-.4*k), s*(9.6-.4*k)))
            y = .7+.18*k
            lanes.append(Bounds((a, y, 33), (b, y+2.05, 34)))
    return all(paved_below(lane, boxes) and not any(lane.intersects(b) for b in boxes)
               for lane in lanes)
