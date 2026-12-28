"""Tres Partes: common head basin feeding three independently lifted sluices."""
import numpy as np

from .historic import oriented_profile


OUTLETS = (-8, 0, 8)


def distribution(c):
    origin = c.d/2+24

    def lay(role, a, b, low, high, front, back):
        c.ashlar(role, ((a+b)/2, (low+high)/2, origin+(front+back)/2),
              (b-a, high-low, back-front))

    # Three dry maintenance tunnels. Continuous shoulders carry the springers.
    for x in (-12, -4, 4, 12):
        lay('pier', x-1, x+1, 0, 17, 0, 30)
        lay('pier', x-.4, x+.4, 17, 21.4, 0, 30)
    for x in OUTLETS:
        c.arch('x', x, origin+15, 30, 17, 21.4, 3.6, .6, 23, 30)
    lay('invert', -12.4, 12.4, 21.4, 22, 0, 30)
    for a,b in [(-11,-6), (-5,-4), (-3,3), (4,5), (6,11)]:
        lay('cheek', a, b, 22, 23.6, 0, .6)
    for a,b in [(-6,-5), (-4,-3), (3,4), (5,6)]:
        lay('weir', a, b, 22, 23, 0, .6)
    for x in (-8, 0, 8):
        lay('pier', x-.5, x+.5, 22, 23.6, .6, 3)
    for x in (-4.5,4.5):
        lay('pier', x-.5, x+.5, 22, 23.6, .6, 3)
    for a,b in [(-11,-8),(-8,-4.5),(-4.5,0),(0,4.5),(4.5,8),(8,11)]:
        lay('road', a, b, 23.6, 24, 0, 3)

    for sign in (-1,1):
        x = sign*4
        # Raking stone stringers span the mixing basin between crosswalk and divider.
        for i in range(10):
            z, y = 3+.5*i, 24+.2*i
            for dx in (-.8,.8):
                profile = [(z,y-.28),(z+.5,y-.08),(z+.5,y+.2),(z,y)]
                c.mesh('stringer', oriented_profile(profile, .36, 'z', origin, x+dx))
            c.mesh('tread', oriented_profile([(z,y),(z+.5,y+.2),(z,y+.2)], 2, 'z', origin, x))
        lay('pier', x-1, x+1, 22, 26, 8, 30)
        for start,end in [(8,19),(21,30)]:
            for dx in (-1, .8):
                lay('guard', x+dx, x+dx+.2, 26, 27, start, end)
        lay('guard', x-1, x+1, 26, 27, 29.6, 30)

        # Ten narrow defensive lights along each flank, above the flood line.
        def side(role, a, b, *args):
            lay(role, *sorted((sign*a,sign*b)), *args)
        side('pier', 11,12.4,22,26,0,30)
        for z in range(0,30,3):
            for a,b in [(0,.7),(2.3,3)]:
                side('pier',11,12.4,26,28,z+a,z+b)
            for a,b in [(0,.35),(2.65,3)]:
                side('pier',11,12.4,28,30,z+a,z+b)
            c.arch('z', origin+z+1.5, sign*11.7, 1.4, 28,30,1.15,.35,11,2)
        side('pier',12,12.4,30,42.6,0,30)
        for z in range(0,30,2):
            side('crown',11,12.4,42.6,43.8,z,z+1)
    c.arch('x', 0, origin+15, 30, 30,42.6,12,1,49,30)

    # Twin guide rebates flank each raised leaf. The gate lintels carry the crosswalk.
    for x in OUTLETS:
        for a,b in [(-3,-1.5),(1.5,3)]:
            lay('pier', x+a,x+b,22,25.5,19,21)
        for a,b in [(-1.5,-1.3),(1.3,1.5)]:
            for start,end in [(19,19.8),(20.2,21)]:
                lay('guide',x+a,x+b,22,25.5,start,end)
        for j in range(6):
            lay('leaf',x-1.5,x+1.5,23+.35*j,23.35+.35*j,19.8,20.2)
        lay('lift',x-.15,x+.15,25.1,25.5,19.85,20.15)
        lay('road',x-3,x+3,25.5,26,19,21)
        for start in (19,20.8):
            lay('guard',x-3,x+3,26,27,start,start+.2)


def distribution_clear(c, lo, hi):
    origin = c.d/2+24

    def free(x,r,y,top,a,b):
        return not np.any((lo[:,0]<x+r) & (hi[:,0]>x-r) & (lo[:,1]<top) &
                          (hi[:,1]>y+.001) & (lo[:,2]<origin+b-.001) &
                          (hi[:,2]>origin+a+.001))

    return (free(0,4.9,24,26.3,0,3) and free(0,10.9,26,28.3,19.25,20.75)
            and free(0,10.9,22,22.9,3,8)
            and all(free(x,.48,23,23.55,0,3) for x in (-5.5,-3.5,3.5,5.5))
            and all(free(x,.75,26,28.3,8,29.6) and all(
                free(x,.9,24.2+.2*i,26.5+.2*i,3+.5*i,3.5+.5*i) for i in range(10))
                    for x in (-4,4))
            and all(free(x,1.29,22,22.99,8,30) and free(x,2.9,.01,16.9,0,30)
                    for x in OUTLETS))
