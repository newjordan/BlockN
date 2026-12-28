"""The marshal's cross: two vaulted streets and a sortie to the lower walk."""
from .grammar import Bounds, paved_below
from .historic import Voids


def streets(c):
    # Leave the square open where the chapel arcade and both streets meet.
    c.slab('wall_walk', -1.5, 1, -20.3, -5, -.3, 0, street='spine')
    c.slab('wall_walk', 1, 1.5, -15.5, -5, -.3, 0)
    c.slab('wall_walk', -18, -1.5, -18.5, -15.5, -.3, 0, street='cross')
    c.slab('wall_walk', -19.8, -18, -18.5, -9.225, -.3, 0, street='upper')
    # Cross the lists through the guarded side arch, not through the curtain.
    c.slab('wall_walk', -32, -2.2, -35, -33, -.3, 0, street='sortie')
    c.slab('wall_walk', -33.8, -32, -35, -5.325, -.3, 0, street='lower')
    for axis, center, start, bays in [('z', 0, -15.5, 4), ('x', -17, -18, 6)]:
        end = start+2.6*bays
        for s in (-1, 1):
            openings = Voids(0)
            for i in range(bays):
                openings.arch((i+.5-bays/2)*2.6, .88, 0, 1.85, .24,
                              f'marshal:{axis}:{s}:{i}', 'window_arch')
            c.run('inner_wall', axis, (start+end)/2, center+s*1.25, end-start,
                  0, 3.1, .5, openings)
        for i in range(4*bays):
            c.arch_head('inner_wall', 'x' if axis=='z' else 'z', center,
                        start+.65*(i+.5), .65, 1, 3.1, .5,
                        voussoir_role='chamber_wedge', street_ring=(axis,i))
        a,b,d,e = start,end,center-1.6,center+1.6
        if axis=='z':
            a,b,d,e = d,e,a,b
        c.slab('light_sill', a,b,d,e,4.6,4.85)


def routes():
    yield Bounds((-.45,0,-20.5),(.45,2,-4.5))
    yield Bounds((-19.55,0,-17.4),(1.3,2,-16.6))
    yield Bounds((-33.55,0,-34.4),(.4,2,-33.6))
    for x,z,start,n,top in [(-19.125,-9.225,-17.4,58,11),(-33.125,-5.325,-34.4,32,6)]:
        yield Bounds((x-.4,0,start),(x+.4,2,z))
        for i in range(n):
            y = top*(i+1)/n
            yield Bounds((x-.4,y,z+.3*i),(x+.4,y+2,z+.3*(i+1)))
        turn = z+.3*(n-1)+.675
        yield Bounds((x-.4,top,z+.3*n),(x+.4,top+2,turn+.4))
        yield Bounds((x-2.1,top,turn-.4),(x+.4,top+2,turn+.4))


def faults(boxes):
    west = [b for b in boxes if b.low[0]<2 and b.high[0]>-36 and -35<b.high[2] and b.low[2]<10]
    for lane in routes():
        near = [b for b in west if b.high[0]>lane.low[0] and b.low[0]<lane.high[0]]
        if not paved_below(lane, near) or any(lane.intersects(b) for b in near):
            yield lane
