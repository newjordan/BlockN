"""The Collar: rear curtain sea lock, shown with its boom across the roadstead."""
from collections import Counter

from .grammar import Bounds, paved_below
from .historic import Voids
from .scarp import chain


def collar(c):
    c.slab('bridge_bed', -14, 14, 26, 54, -4.4, -4)
    c.run('plinth', 'x', 0, 27.5, 12, -4, -.3, 3)
    c.slab('wall_walk', -6, 6, 26, 29, -.3, 0)
    # Wide unloading steps descend into the common turning basin.
    for i in range(10):
        z, y = 29+.36*i, -.18*(i+1)
        c.run('plinth', 'x', 0, z+.18, 12, -4, y-.2, .36)
        for j in range(12):
            c.member('drum_flag', j-6, j-5, y-.2, y, z, z+.36, strand=(i,j))
    c.run('gate_passage', 'z', 43.5, 0, 13, -4, 2.7, 1)
    for s in (-1, 1):
        x = s*10
        c.run('plinth', 'z', 31.5, x, 11, -4, -.3, 8)
        c.slab('wall_walk', x-4, x+4, 26, 37, -.3, 0)
        for i in range(32):
            z, y = 27.4+.3*i, 6*i/32
            if i:
                c.run('plinth', 'x', s*8, z+.15, 2, 0, y, .3)
            c.member('drum_step', s*8-1, s*8+1, y, y+6/32, z, z+.3, sea_rise=(s,i))
        c.run('gate_passage', 'z', 43.5, s*5.75, 13, -4, 2.7, .5)
        c.ashlar('plinth', (x, .85, 43.5), (8, 9.7, 13))
        for i in range(26):
            c.arch_head('gate_tower', 'x', s*3, 37.25+i*.5, .5, 2.5, 2.7, .5,
                        voussoir_role='gate_arch', sea_ring=(s,i))
        # Each looped watch room has its own transverse stone barrel.
        for z in (42.5, 49.5):
            v = Voids(6)
            if z < 45:
                v.arch(0, 1, 6, 8.2, .4, f'watch:{s}', 'door_arch')
            else:
                for j in (-2, 0, 2):
                    v.rect(j, .32, 6.9, 1.8, 'sea loop')
            c.run('mural_tower', 'x', x, z, 8, 6, 13, 1, v)
        for u in (7, 13):
            c.run('mural_tower', 'z', 46, s*u, 6, 6, 9, 2)
            c.run('mural_tower', 'z', 46, s*(6.5 if u == 7 else 13.5), 6, 9, 12, 1)
        for i in range(12):
            c.arch_head('keep_wall', 'x', x, 43.25+.5*i, .5, 2, 9, 1,
                        voussoir_role='chamber_wedge', look_ring=(s,i))
        c.slab('tower_deck', x-4, x+4, 43, 49, 12, 13)
        c.battlement(x-4, x+4, 42, 50, 13, .85, 1, .66)
        c.banner(x, 46, 13)
        # Return cheeks carry the anchor sockets; two half chains share a low point.
        c.run('buttress', 'z', 51, s*7, 2, -4, 6, 2)
        c.member('bridge_socket', s*6-.35, s*6+.35, .3, 1.1, 50.6, 51.4, bollard=s)
        chain(c, (0, -.55, 51), (s*5.7, .7, 51), s, 'boom')
    c.slab('wall_walk', -14, 14, 37, 50, 5.7, 6)
    c.battlement(-6, 6, 37, 50, 6, .8, 1, .6, faces='fb')


def lanes():
    yield Bounds((-8.5, 0, 26.2), (8.5, 2, 27.3))
    for s in (-1, 1):
        yield Bounds((3*s-.7, 0, 26.2), (3*s+.7, 2, 29))
        for i in range(10):
            z, y = 29+.36*i, -.18*(i+1)
            yield Bounds((3*s-.7, y, z), (3*s+.7, y+2, z+.36))
        for i in range(32):
            z, y = 27.4+.3*i, 6*(i+1)/32
            yield Bounds((8*s-.6, y, z), (8*s+.6, y+2, z+.3))
        yield Bounds((8*s-.6, 6, 37), (8*s+.6, 8, 40))
        yield Bounds((10*s-.6, 6, 39.5), (10*s+.6, 8, 48.6))
        yield Bounds((3*s-1.6, -4, 32.6), (3*s+1.6, 3.5, 50.5))
    yield Bounds((-5, -4, 33), (5, 2, 36.8))
    yield Bounds((-.6, 6, 39.5), (.6, 8, 49))


def faults(boxes):
    local = [b for b in boxes if b.high[2] > 26 and b.low[0] < 14 and b.high[0] > -14]
    for lane in lanes():
        near = [b for b in local if b.overlap(lane, 2) > 0]
        if not paved_below(lane, near) or any(lane.intersects(b) for b in near):
            yield lane


def intact(parts):
    for tag, count in [('sea_ring', 26), ('look_ring', 12), ('sea_rise', 32)]:
        found = Counter(p.parameters[tag] for p in parts if tag in p.parameters and
                        (tag == 'sea_rise' or p.parameters.get('keystone')))
        if found != Counter((s,i) for s in (-1,1) for i in range(count)):
            return False
    return all(sorted(p.parameters['link'] for p in parts if p.parameters.get('tackle') == (s,'boom'))
               == list(range(43)) for s in (-1,1))
