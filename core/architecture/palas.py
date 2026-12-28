"""Eastern Palas: two orders of loggias below a segmental Singers' vault."""
import math

from .historic import Voids, oriented_profile
from .castleworks import vertices


# Seven window axes align the lower openings with the ravine balcony.
RINGS = 42
CUTS = 21


def singers_hall(c, X, Y, Z):
    c.PALETTE.update(rib=(167, 79, 47, 255), web=(239, 210, 150, 255),
                     pavement=(125, 106, 97, 255))
    for side in (-1, 1):
        z = 3.1 + side*5
        # Continuous sleeper walls under both lines of arcade.
        c.run('hall', 'x', X(-28.5), Z(z), X(33), Y(0), Y(21.65), Z(1.1), grade='concept')
        for tier, (floor, spring, top, count) in enumerate(((22.05, 24.28, 26.75, 7),
                                                            (26.75, 29.25, 31, 14))):
            openings = Voids(Y(floor))
            pitch = X(33)/count
            # Limit rise independently of pitch on wide, low variants.
            radius = min(1.36, pitch*.37, Y(top)-Y(spring)-.36)
            for i in range(count):
                openings.arch((i+.5-count/2)*pitch, radius, Y(floor), Y(spring), .21,
                              f'{side}:{tier}:{i}', 'rib')
            c.run('hall', 'x', X(-28.5), Z(z), X(33), Y(floor), Y(top), Z(.84),
                  openings, palas_order=tier)
            for i in range(1, count):
                x = X(-45)+i*pitch
                for a, b, width in ((floor, floor+.26, .96), (floor+.26, spring-.24, .62),
                                    (spring-.24, spring, 1)):
                    c.ashlar('tracery', (x, (Y(a)+Y(b))/2, Z(z-side*.54)),
                             (width*(pitch-2*radius), Y(b)-Y(a), Z(.24)))
        edge = 3.1+side*8.5
        for j in range(29):
            c.add('framing', (X(-44.6+j*1.15), Y(26.23), Z(z+side*1.86)),
                  (X(.22), Y(.34)-Y(0), Z(3.72)))
        c.slab('pavement', X(-45), X(-12), *sorted((Z(z+side*.42), Z(edge))),
               Y(26.4), Y(26.75), module=1.2)
        c.run('tracery', 'x', X(-28.5), Z(z-side*.32), X(33), Y(26.75), Y(27.72), Z(.2))
    c.slab('pavement', X(-45), X(-12), Z(-5.4), Z(11.6), Y(21.65), Y(22.05), module=1.2)
    # Deeper transverse ribs every bay; the extrados stays below the ridge roof.
    for row in range(RINGS):
        rib = row % 6 in (0, 5)
        for k in range(CUTS):
            profile = []
            for j, outer in ((k, False), (k, True), (k+1, True), (k+1, False)):
                t = math.pi*j/CUTS
                r, rise = (5.42, 2.72) if outer else (4.58, 1.96 if rib else 2.28)
                profile.append((Z(r*math.cos(t)), Y(31+rise*math.sin(t))))
            stone = oriented_profile(profile, X(33/RINGS), 'z', Z(3.1), X(-45+(row+.5)*33/RINGS))
            c.mesh('rib' if rib else 'web', stone, barrel=row, cut=k, keystone=k == CUTS//2)


def intact(parts):
    """Check both orders' keys and the four common vertices at every radial bed."""
    keys = set()
    rows = {}
    for p in parts:
        tags = p.parameters
        if 'palas_order' in tags and tags.get('keystone'):
            keys.add(tags['opening_id'])
        if 'barrel' in tags:
            rows[tags['barrel'], tags['cut']] = {tuple(round(float(x), 5) for x in v) for v in vertices(p)}
    return (keys == {f'{s}:{t}:{i}' for s in (-1, 1) for t in range(2) for i in range(7*(1+t))}
            and all(len(rows.get((r, k), set()) & rows.get((r, k+1), set())) == 4
                    for r in range(RINGS) for k in range(CUTS-1)))


def passage(boxes):
    """Canonical palace, from the covered balcony through to the dais end."""
    from .grammar import Bounds, paved_below
    for x0, x1, z0, z1 in ((-24.4, -23.2, -8, 3.7), (-40, -16, 2.5, 3.7)):
        lane = Bounds((x0, 34.05, z0), (x1, 36.15, z1))
        if not paved_below(lane, boxes) or any(lane.intersects(b) for b in boxes):
            return False
    return True
