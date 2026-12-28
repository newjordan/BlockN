"""Timber channel study. Y up, metres, street to negative Z. Not hydraulics."""
from itertools import pairwise

from .historic import oriented_profile


def eave_channel(left, right, lip, rafters, soffit, *, exit_y):
    """Yield separately editable (role, solid) pieces for one straight eave.

    Centre an 80 mm square open leader on the first rafter, outside
    the entry. Grade both beds 1:100 towards it. Suspend the back cheek
    from the pitched underside `soffit(z)` at each rafter. The dimensions
    are design choices: allow 50 mm on each side of the drip line and a
    clear vertical drop below the 100 mm square outlet.
    """
    front, back = lip-.05, lip+.05
    if not rafters:
        raise ValueError('Expected at least one rafter')
    a, b = rafters[0]-.04, rafters[0]+.04
    if not (left < a-.01 and b+.01 < right and rafters[-1]+.02 < right
            and all(v-u > .08 for u, v in pairwise(rafters))):
        raise ValueError('Leader and rafter centres must fit inside the run')

    # Highest rim 20 mm below the lowest point of the back hanger seat.
    low = min(soffit(back-.01), soffit(back)) - .07 - .01*max(a-left, right-b)
    if not exit_y < low-.01:
        raise ValueError('Leader must discharge below the channel')

    def bed(x):
        return low + .01*max(a-x, 0., x-b)

    def plank(x0, x1, z0, z1, bottom, top):
        section = [(x0, bottom(x0)), (x1, bottom(x1)), (x1, top(x1)), (x0, top(x0))]
        return oriented_profile(section, z1-z0, 'x', 0, (z0+z1)/2)

    def base(x):
        return bed(x)-.01

    def rim(x):
        return bed(x)+.05

    def foot(x):
        return exit_y

    for z in (front, back-.01):
        for u, v in pairwise((left, a, b, right)):
            yield 'cheek', plank(u, v, z, z+.01, base, rim)
        yield 'leader', plank(a, b, z, z+.01, foot, base)
    # Side boards fit *under* the beds; no sill across the open throat.
    for x in (a-.01, b):
        yield 'leader', plank(x, x+.01, front, back, foot, base)
    yield 'invert', plank(left, a, front+.01, back-.01, base, bed)
    for u, v in pairwise((b, *rafters[1:], right)):
        yield 'invert', plank(u, v, front+.01, back-.01, base, bed)

    for x in rafters:
        # Bottom edge follows X fall; top follows roof pitch along Z.
        strap = plank(x-.02, x+.02, back-.01, back, rim, lambda _: soffit(back))
        for p in strap.vertices:
            if p[1] > rim(p[0])+.01:
                p[1] = soffit(p[2])
        yield 'hanger', strap
