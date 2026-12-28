"""Twin stair keep over the four cisterns. All dimensions in metres, Y up."""
from .historic import Voids
from .grammar import Bounds, paved_below


def great_tower(c):
    wells = []
    for s in (-1, 1):
        a, b = sorted((7*s, 9*s))
        wells.append((a, b, 11.05, 15.25))
        loops = Voids(0)
        for base in (0, 11):
            for k in (10, 25, 40):
                loops.rect(.3*k-8.25, .24, base+.2*k+1, 1.1, f'loop:{s}:{base}:{k}')
            # Single bridging stones seated between the two leaves of the wall.
            for k in range(55):
                y = base+.2*(k+1)
                c.add('stair', (s*8, y-.1, .3*k-1.1), (2, .2, .3), flight=(s, base), rise=k+1)
            doors = Voids(base)
            for end in (-1, 1):
                doors.arch(end*9.125, .6, base, base+2.25, .23, f'foot:{s}:{base}:{end}', 'door_arch')
            c.run('inner_wall', 'z', 7, s*6.5, 20, base, base+4, 1, doors)
            c.run('inner_wall', 'z', 7, s*6.8, 20, base+4, base+10.6, .4)
            c.slab('wall_walk', a, b, -3, -1.25, base+10.6, base+11)
            c.slab('wall_walk', a, b, 15.25, 17, base+10.6, base+11)
            if s < 0:
                loops.arch(-9.125, .64, base, base+2.2, .22, f'service:{base}', 'door_arch')
        c.run('keep_wall', 'z', 7, s*9.5, 20, 0, 21.6, 1, loops)
        for z in (-2.5, 16.5):
            x = 11.5*s
            if s < 0 and z < 0:
                x, z = -15.5, -5.5
            c.shell('corner_turret', x-1.5, x+1.5, z-1.5, z+1.5, 0, 27, .65)
            c.slab('turret_deck', x-.85, x+.85, z-.85, z+.85, 26.7, 27)
            c.cone_roof('turret_roof', x, z, 27, 33, 2.3, sides=8, course=.45)
        # Deep seats under the paired north and south hall windows.
        for z in (-2.6, 16.6):
            c.ashlar('pilaster', (s*3.7, 11.19, z), (2.5, .38, .8))
            c.slab('light_sill', s*3.7-1.3, s*3.7+1.3, z-.42, z+.42, 11.38, 11.53, seat=True)
        lights = Voids(0)
        if s < 0:
            lights.arch(0, 1.4, 0, 2.9, .45, 'donjon:entry', 'gate_arch')
        else:
            lights.arch(0, 1.4, 11.3, 13, .4, 'donjon:fire', 'chamber_wedge')
        for x in (-3.7, 3.7):
            for offset in (-.55, .55):
                lights.arch(x+offset, .37, 11.84, 14.4, .16, f'pair:{s}:{x+offset}', 'window_arch')
        for x in ((-2, 0, 2) if s < 0 else (-2, 2)):  # Keep smoke out of the hall.
            lights.arch(x, .61, 16, 18, .25, f'crown:{s}:{x}', 'window_arch')
        c.run('keep_wall', 'x', 0, 7+s*10.5, 20, 0, 21.6, 1, lights)

    for base in (0, 11):
        for j in range(25):
            c.arch_head('keep_wall', 'x', 0, -2.6+.8*j, .8, 6, base+4, .6,
                        voussoir_role='chamber_wedge' if j%4 == 0 else 'keep_wall', barrel=(base, j))
        c.slab('wall_walk', -7, 7, -3, 17, base+10.6, base+11)
    # Complete the fighting platform without paving across either stair mouth.
    for a, b, edge, end in wells:
        c.slab('wall_walk', a, b, -1.25, edge, 21.6, 22)
        c.run('parapet', 'z', (edge+end)/2, a-.17 if a>0 else b+.17, end-edge, 22, 23, .34)
        c.run('parapet', 'x', (a+b)/2, edge-.17, 2, 22, 23, .34)
    c.slab('wall_walk', -10, 10, -4, 18, 21.6, 22, cutouts=[(-9, 9, -3, 17)])
    c.battlement(-10, 10, -4, 18, 22, .9, 1, .7, faces='fbr')
    c.battlement(-10, 10, 14, 18, 22, .9, 1, .7, faces='l')
    from .solar import service_range
    service_range(c)

    # A recessed firebox exhausts into an external three-leaf stack.
    c.ashlar('plinth', (0, 5.5, 19), (3.6, 11, 2))
    c.slab('portal_shaft', -1.8, 1.8, 15.9, 17, 11, 11.3)
    c.slab('portal_shaft', -1.8, 1.8, 18, 20, 11, 11.3)
    c.run('keep_wall', 'x', 0, 19.75, 3.6, 11.3, 26, .5)
    for s in (-1, 1):
        c.run('keep_wall', 'z', 18.75, s*1.6, 1.5, 11.3, 26, .4)
        c.run('portal_shaft', 'x', s*1.6, 16.7, .4, 11.3, 14.9, .6)
    c.run('chamber_hood', 'x', 0, 16.6, 4.2, 14.9, 15.3, .8)
    c.run('keep_wall', 'x', 0, 18.2, 2.8, 22, 26, .4)
    c.slab('light_sill', -2, 2, 17.8, 20.2, 26, 26.3, cutouts=[(-1.4, 1.4, 18.4, 19.5)])
    return {'floors': [0, 11, 22], 'stairs': 2, 'turrets': 4}


def routes():
    yield Bounds((-.5, 0, -4.9), (.5, 2, -1.6))
    yield Bounds((-.5, 11, -.95), (.5, 13, 15.8))
    yield Bounds((-1, 11.3, 18.5), (1, 27, 19.4))
    for y, z in ((0, -2.125), (22, 16.125)):
        yield Bounds((-8.45, y, z-.4), (8.45, y+2.05, z+.4))
    for x in (-8, 8):
        # Turn just inside each doorway to skirt the stone window seats.
        for z, inner in ((-2.125, -.8), (16.125, 14.8)):
            u = x*5.5/8
            yield Bounds((min(x,u)-.45, 11, z-.4), (max(x,u)+.45, 13.05, z+.4))
            yield Bounds((u-.4, 11, min(z,inner)-.4), (u+.4, 13.05, max(z,inner)+.4))
            yield Bounds((min(0,u)-.4, 11, inner-.4), (max(0,u)+.4, 13.05, inner+.4))
        for y, start, stop in ((0,-2.5,-1.25), (11,15.25,16.5), (11,-2.5,-1.25), (22,15.25,16.5)):
            yield Bounds((x-.45, y, start), (x+.45, y+2.05, stop))
        for base in (0, 11):
            for k in range(55):
                z, y = .3*k-1.25, base+.2*(k+1)
                yield Bounds((x-.45, y, z), (x+.45, y+2.05, z+.3))


def broken(boxes):
    local = [b for b in boxes if b.high[2] > -5 and b.low[2] < 20 and b.low[0] < 9 and b.high[0] > -9]
    for lane in routes():
        near = [b for b in local if b.low[1] < lane.high[1] and b.high[1] >= lane.low[1]-1e-5]
        if not paved_below(lane, near) or any(lane.intersects(b) for b in near):
            yield lane
