"""The Cataracts: paired overshot pits below the castellum's four sluices."""
from math import cos, sin, tau

import numpy as np

from .historic import oriented_profile


def runner(c, x, z):
    """A stationary stone model of a scoop wheel on transverse trunnions."""
    def sector(role, inner, outer, a, b, width):
        # Seat radial blades on the flat rim chords and square axle faces.
        def point(r, t):
            if r == 0:
                r = .5/max(abs(cos(t)), abs(sin(t)))
            elif r in (4, 4.4):
                r *= cos(tau/64)/cos(t-a-tau/64)
            return 16+r*cos(t), 12+r*sin(t)

        points = [point(inner,a), point(outer,a), point(outer,b), point(inner,b)]
        c.mesh(role, oriented_profile(points, width, 'z', z, x))

    c.ashlar('axle', (x, 12, z+16), (5, 1, 1))
    for i in range(32):
        a, b = tau*i/32, tau*(i+1)/32
        sector('rim', 4, 4.4, a, b, 3)
        sector('scoop', 4.4, 5, a, a+.045, 3)
        if not i % 4:
            sector('spoke', 0, 2, a, a+.13, 1)
            sector('spoke', 2, 4, a, a+.13, 1)


def mill(c):
    z = c.d/2+24

    def lay(role, a, b, low, high, start, end):
        c.ashlar(role, ((a+b)/2, (low+high)/2, z+(start+end)/2),
                 (b-a, high-low, end-start))

    # Descending spine, with a level turning platform across both vault crowns.
    lay('pier', -1.5, 1.5, 0, 22, 0, 24)
    for i in range(10):
        lay('tread', -1.5, 1.5, 22, 24-.2*i, .5*i, .5*i+.5)
    for s in (-1, 1):
        def side(role, a, b, *args):
            lay(role, *sorted((s*a, s*b)), *args)

        side('cheek', 1.5, 2, 0, 25, 0, 10)
        side('cheek', 7, 8, 0, 24, 0, 10)
        for i in range(10):
            side('pier', 2, 7, 0, 17, i, i+.5)
            side('cascade', 2, 7, 17, 22.5-.5*i, i, i+1)
        # Project the lip over the upstream quadrant, carried on side ledges.
        for a, b in ((2, 2.7), (6.3, 7)):
            side('pier', a, b, 6, 17.4, 10, 14)
        side('invert', 2, 7, 17.4, 18, 10, 14)
        side('invert', 2, 7, 0, 6, 10, 24)
        for a, b in ((1.5, 2), (7, 8)):
            side('pier', a, b, 0, 19, 10, 24)
        side('pier', 1.5, 1.6, 19, 22, 10, 24)
        side('pier', 7.4, 8, 19, 22, 10, 24)
        c.arch('x', s*4.5, z+17, 14, 19, 22, 2.9, .4, 19, 14)
        runner(c, s*4.5, z)

        # Open loggia on the outboard abutment; transverse return parapets.
        for i in range(4):
            start = 10+i*3.5
            side('guard', 7, 8, 22, 23, start, start+3.5)
            for a,b in ((0,.65),(2.85,3.5)):
                side('pier', 7, 8, 23, 25, start+a, start+b)
            for a,b in ((0,.25),(3.25,3.5)):
                side('pier', 7, 8, 25, 27, start+a, start+b)
            c.arch('z', z+start+1.75, s*7.5, 1, 25, 27, 1.5, .4, 11, 2)
        side('guard', 1.5, 7, 22, 23, 10, 10.5)
        for i in range(7):
            side('crown', 7, 8, 27, 28, 10+2*i, 11+2*i)
    lay('guard', -7, 7, 22, 23, 23.5, 24)


def mill_clear(c, lo, hi):
    z = c.d/2+24

    def free(x, radius, y, top, a, b):
        return not np.any((lo[:,0]<x+radius) & (hi[:,0]>x-radius) &
                          (lo[:,1]<top) & (hi[:,1]>y+.001) &
                          (lo[:,2]<z+b-.001) & (hi[:,2]>z+a+.001))

    return (all(free(0, 1.3, 24-.2*i, 26.3-.2*i, i*.5, i*.5+.5) for i in range(10))
            and free(0, 1.3, 22, 24.3, 5, 11) and free(0, 6.9, 22, 24.3, 11, 23.5)
            and all(all(free(x, 2.4, 22.5-.5*i, 23.4-.5*i, i, i+1) for i in range(10))
                    and free(x, 2.4, 18, 18.9, 10, 14)
                    and free(x, 1.6, 6, 6.9, 10, 24)
                    and free(x, 2.4, 6, 19, 21.1, 24) for x in (-4.5, 4.5)))
