"""Interpretive Kempenich east house: paired barrel vaults and courtyard vice."""
import math
from .historic import Voids, hull
from .grammar import Bounds, paved_below


def family_house(c, X, Y, N):
    c.PALETTE.update(rib=(166, 77, 53, 255), web=(232, 210, 170, 255), pavement=(184, 158, 118, 255))
    door = Voids(Y(-1))
    door.arch(0, N(.78), Y(4.58), Y(6.55), N(.22), 'solar', 'rib')
    c.run('hall', 'z', N(-7.8), X(5.81), N(10.8), Y(-1), Y(16.5), X(.42), door, family=True)
    c.slab('terrace', X(6.6), X(14.38), N(-11.6), N(-3), Y(-.35), Y(.08))
    # Lower twin cells share a spine; above, a single transverse span.
    for i in range(12):
        for level, bottom, spring, top in [('cellar', .08, 1.96, 4.24), ('solar', 4.58, 7.95, 12.65)]:
            holes = Voids(Y(bottom))
            for j, offset in enumerate((-2.15, 2.15) if level == 'cellar' else (0,)):
                r = min(N(1.53), Y(1.78)) if level == 'cellar' else min(N(3.53), Y(4.1))
                holes.arch(N(offset), r, Y(bottom), Y(spring), N(.34), f'{level}:{i}:{j}',
                           'rib' if i % 3 == 0 else 'web')
            c.run('hall', 'z', N(-7.3), X(6.02+(i+.5)*8.36/12), N(8.6), Y(bottom), Y(top),
                  X(8.36/12), holes, family=True)
    for h in (4.24, 12.65):
        c.slab('pavement', X(6.02), X(14.38), N(-11.6), N(-3), Y(h), Y(h+.34), family_floor=h)

    # Square lower cage shares its east face with the house. The stair stones
    # penetrate a coursed newel; a fan landing opens to the solar sill.
    entry = Voids(Y(.08))
    entry.arch(0, X(.78), Y(.08), Y(2.08), X(.24), 'vice', 'rib')
    for z, opening in ((-6.05, entry), (-9.55, None)):
        c.run('tower', 'x', X(3.65), N(z), X(3.9), Y(.08), Y(14), N(.4), opening, family=True)
    c.run('tower', 'z', N(-7.8), X(1.9), N(3.1), Y(.08), Y(14), X(.4))
    for k in range(12):
        c.mesh('dress', hull([(X(3.65+.31*math.cos(a)), Y(h), N(-7.8+.31*math.sin(a)))
                              for a in (j*math.tau/24 for j in range(24))
                              for h in (.08+k*.55, .63+k*.55)]), newel=k)
    for k in range(31):
        top = .08+.15*min(k+1, 30)
        c.mesh('stair', hull([(X(3.65+r*math.cos(a)), Y(h), N(-7.8-r*math.sin(a)))
                              for a in ((k-6)*math.pi/12, (k-5)*math.pi/12)
                              for r in (.26, 1.54) for h in (max(.08, top-.24), top)]), vice=k)
    c.slab('pavement', X(5.1), X(6.02), N(-8.42), N(-7.18), Y(4.34), Y(4.58), threshold=True)
    c.slab('cornice', X(1.7), X(5.6), N(-9.75), N(-5.85), Y(14), Y(14.35))


def intact(parts):
    keys = {'solar', 'vice'} | {f'{level}:{i}:{j}' for level, n in [('solar', 1), ('cellar', 2)]
                                 for i in range(12) for j in range(n)}
    return (keys == {p.parameters['opening_id'] for p in parts if p.parameters.get('family')
                     and p.parameters.get('keystone')}
            and all({p.parameters[tag] for p in parts if tag in p.parameters} == set(range(n))
                    for tag, n in [('vice', 31), ('newel', 12)]))


def passage(boxes):
    # Match each radial tread's actual exported envelope, including its rise.
    stairs = [b for b in boxes if b.low[0] > 2 and b.high[0] < 5.3 and b.low[2] > 6.2
              and b.high[2] < 9.4 and b.high[1] <= 13.381]
    for k in range(31):
        angles = ((k-6)*math.pi/12, (k-5)*math.pi/12)
        top = 8.88+.15*min(k+1, 30)
        points = [(3.65+r*math.cos(a), h, 7.8+r*math.sin(a)) for a in angles
                  for r in (.26, 1.54) for h in (max(8.88, top-.24), top)]
        envelope = [f(axis) for f in (min, max) for axis in zip(*points)]
        if not any(all(abs(u-v) < 1e-4 for u, v in zip(envelope, (*b.low, *b.high))) for b in stairs):
            return False
    for lane in (Bounds((3.2, 8.88, 4), (4.1, 10.98, 6.25)),
                 Bounds((5.1, 13.38, 7.32), (13.7, 15.48, 8.28))):
        if not paved_below(lane, boxes) or any(lane.intersects(b) for b in boxes):
            return False
    return True
