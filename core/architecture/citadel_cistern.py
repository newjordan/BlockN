"""Castellum aquae: twin settling trains above three blind storage vaults."""
import numpy as np


def receiving_court(c):
    origin = c.d/2

    def course(role, a, b, low, high, front=0, back=24):
        c.ashlar(role, ((a+b)/2, (low+high)/2, origin+(front+back)/2),
                 (b-a, high-low, back-front))

    # Three parallel tunnels, their common piers shouldered at spring level.
    for x in (-9, -3, 3, 9):
        course('pier', max(-10,x-1), min(10,x+1), 0, 12.5)
        course('pier', x-.4, x+.4, 12.5, 15.5)
    for x in (-6, 0, 6):
        c.arch('x', x, origin+12, 24, 12.5, 15.5, 2.6, .6, 17, 17)
    course('road', -9.4, 9.4, 15.5, 16)
    for i in range(40):
        course('tread', -1.5, 1.5, 16, 16+.2*(i+1), 1+.4*i, 1+.4*(i+1))
    course('road', -1.5, 1.5, 16, 24, 17, 24)

    for s in (-1, 1):
        def side(role, a, b, *args):
            course(role, *sorted((s*a, s*b)), *args)

        # Short cross walls under a continuous tank lining; no solid podium.
        for z in range(0, 24, 3):
            side('pier', 2, 7, 16, 21, z, z+1)
        side('pier', 2, 7, 16, 21, 23, 24)
        side('invert', 2, 7, 21, 21.6)
        side('cheek', 1.5, 2, 16, 24.45)
        side('cheek', 7, 8, 16, 24)
        # Inlet falls into first sump, then overflow over two descending crests.
        x = (3+c.w/2)/2
        side('cheek', 2, 7, 21.6, 24.2, 0, 1)
        for a,b in [(2,x-.5),(x+.5,7)]:
            side('cheek', a, b, 24.2, 25.6, 0, 1)
        side('weir', 2, 7, 21.6, 23.45, 9, 9.6)
        side('weir', 2, 7, 21.6, 23, 21, 24)
        for a,b in [(2,3),(4,5),(6,7)]:
            side('cheek', a, b, 23, 24.6, 21, 24)
        side('guard', 1.5, 8, 24.6, 26, 23, 24)
        side('guard', 1.5, 2, 24.45, 24.6, 23, 24)
        side('guard', 7, 8, 24, 24.6, 23, 24)

        # Arcaded clerestory carried on continuous perimeter walls.
        side('pier', 8, 9.4, 16, 24)
        for i in range(6):
            z = i*4
            side('pier', 8, 9.4, 24, 25, z, z+1)
            side('pier', 8, 9.4, 24, 25, z+3, z+4)
            side('pier', 8, 9.4, 25, 27, z, z+.6)
            side('pier', 8, 9.4, 25, 27, z+3.4, z+4)
            c.arch('z', origin+z+2, s*8.7, 1.4, 25, 27, 1.4, .4, 11, 2)
        side('pier', 8.6, 9.4, 27, 36)
        for i in range(12):
            side('crown', 8.6, 9.4, 36, 37, 2*i, 2*i+1)
    if c.variant not in ('watermill','distribution'):
        course('guard', -1.5, 1.5, 24, 26, 23, 24)
    c.arch('x', 0, origin+12, 24, 27, 36, 8.6, .6, 37, 24)


def court_clear(c, lo, hi):
    def free(a, b, y, top, start, end):
        return not np.any((lo[:,0]<b) & (hi[:,0]>a) & (lo[:,1]<top) &
                          (hi[:,1]>y+.001) & (lo[:,2]<c.d/2+end-.001) &
                          (hi[:,2]>c.d/2+start+.001))
    for i in range(40):
        y = 16+.2*(i+1)
        if not free(-1.3,1.3,y,y+2.3,1+.4*i,1.4+.4*i):
            return False
    x = (3+c.w/2)/2
    return (free(-1.3,1.3,16,18.3,0,1) and free(-1.3,1.3,24,26.3,17,24 if c.variant in ('watermill','distribution') else 23)
            and all(free(s*x-.49,s*x+.49,24.21,25.3,0,1) and
                    free(s*4.5-2.4,s*4.5+2.4,23.46,24,1,21) and
                    all(free(s*t-.49,s*t+.49,23,24,21,24) for t in (3.5,5.5))
                    for s in (-1,1)))
