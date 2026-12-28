"""Four linked siege tanks, two draw shafts and the water bailiff's walk."""
from .grammar import Bounds, paved_below
from .historic import Voids


WELLS = (-7.5, 7.5)


def reservoirs(c):
    c.slab('plinth', -10.5, 10.5, -11, 19, -7.9, -7.5)
    for x in range(-10, 11, 5):
        drains = Voids(-7.5)
        if abs(x) < 10:
            for z in (1, 14):
                drains.arch(z-4, .75, -7.5, -6, .3, f'equalizer:{x}:{z}', 'door_arch')
        c.run('plinth', 'z', 4, x, 28, -7.5, -2.5, 1, drains)
    c.run('plinth', 'x', 0, 18.5, 21, -7.5, 0, 1)
    gates = Voids(-7.5)
    for i, x in enumerate((-7.5, -2.5, 2.5, 7.5)):
        gates.arch(x, 1, -5, -3.4, .4, f'tank:{i}', 'door_arch')
        # A dry inspection tongue projects from each portal over the sump.
        c.run('plinth', 'z', -9, x+.55, 2, -7.5, -5.3, .6)
        c.run('plinth', 'z', -8, x-1.4, 4, -7.5, -5.3, .6)
        c.slab('wall_walk', x-1.8, x+.9, -10, -8, -5.3, -5, jetty=i)
        c.slab('wall_walk', x-1.8, x-.85, -8, -6, -5.3, -5, jetty=i)
        for j in range(-6, 22):
            if x in WELLS and j in (-4, -3):
                continue
            tag = {'vault':'cistern', 'bay':(i,j)} if j >= 0 else {'throat_ring':(i,j)}
            c.arch_head('keep_wall', 'x', x, j-3.5, 1, 2, -2.5, .5,
                        voussoir_role='chamber_wedge', **tag)
    c.run('inner_wall', 'x', 0, -10.5, 21, -7.5, -2, 1, gates)
    for x in WELLS:
        # Stepped haunches narrow the missing two rings to a square throat.
        for s in (-1, 1):
            for k in range(5):
                width = .8+.25*k
                c.run('keep_wall', 'z', -7, x+s*(2.5-width/2), 2,
                      -2.5+.43*k, -2.07+.43*k, width, corbel=(x,s,k))
        c.slab('light_sill', x-2.5, x+2.5, -8, -6, -.35, 0,
               cutouts=[(x-.7,x+.7,-7.7,-6.3)])
        c.ring('portal_shaft', x, -7, 1.1, .43, 0, .8, shaft=x)
        c.ring('light_sill', x, -7, 1.2, .58, .8, 1, lip=x)
    c.slab('wall_walk', -10.5, 10.5, -10.5, -5, -.35, 0,
           cutouts=[(x-2.5,x+2.5,-8,-6) for x in WELLS])
    gallery(c)


def gallery(c):
    c.slab('plinth', -18, 10.5, -14.5, -11, -5.4, -5,
           cutouts=[(-8.8,-8.5,-13.5,-11.5)])
    c.add('plinth', (-8.65,-5.3,-12.5), (.3,.2,2))
    c.run('inner_wall', 'x', -3.75, -14.25, 28.5, -5, -2, .5)
    c.run('inner_wall', 'x', -16.75, -14.25, 1.5, -2, 0, .5)
    c.run('inner_wall', 'x', -13.75, -10.75, 6.5, -5, 0, .5)
    c.run('inner_wall', 'z', -12.5, 10.25, 3, -5, -.35, .5)
    c.run('inner_wall', 'z', -12.5, -17.75, 3, -5, 0, .5)
    c.run('inner_wall', 'x', 0, -10.25, 20, -2, -.35, .5)
    for j in range(25):
        c.arch_head('keep_wall', 'z', -12.5, -9.6+.8*j, .8, 1.5, -2, .5,
                    voussoir_role='chamber_wedge', bailiff_ring=j)
    # West arcade's first bay opens directly onto the stair landing.
    c.ashlar('plinth', (-16.75,-2.5,-12.5), (1.5,5,3))
    c.slab('wall_walk', -17.5, -16, -15.5, -14.5, -.35, 0)
    for i in range(25):
        y = -.2*(i+1)
        x = -15.85+.3*i
        if i < 23:
            c.ashlar('plinth', (x,(y-5.2)/2,-12.5), (.3,y+4.8,2))
        c.add('stair', (x,y-.1,-12.5), (.3,.2,2), descent=i)


def lanes():
    yield Bounds((-17.1,0,-17),(-16.3,2,-12.1))
    yield Bounds((-17.1,0,-12.9),(-16,2,-12.1))
    for i in range(25):
        y = -.2*(i+1)
        yield Bounds((-16+.3*i,y,-12.9),(-15.7+.3*i,y+2,-12.1))
    yield Bounds((-8.5,-5,-12.9),(8,-3,-12.1))
    for x in (-7.5,-2.5,2.5,7.5):
        yield Bounds((x-.4,-5,-12.9),(x+.4,-3,-8.3))
        yield Bounds((x-1.7,-5,-9.2),(x+.4,-3,-8.4))
        yield Bounds((x-1.7,-5,-9.2),(x-.9,-3,-6.2))


def faults(boxes):
    local = [b for b in boxes if b.low[1]<2 and b.high[2]>-18 and b.low[2]<-5]
    for lane in lanes():
        if not paved_below(lane, local) or any(lane.intersects(b) for b in local):
            yield lane
    for x in WELLS:
        bucket = Bounds((x-.31,-7.5,-7.31),(x+.31,2,-6.69))
        if any(bucket.intersects(b) for b in local):
            yield bucket
