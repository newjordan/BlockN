"""Saint Maurice: a covered way turns into the soldiers' chapel."""
from math import cos, sin, pi

from .grammar import Bounds, paved_below
from .historic import Voids, hull


def chapel(c):
    start = len(c.placements)
    c.slab('wall_walk', -4, 4, -7, 7, -.32, 0)
    c.slab('wall_walk', -12, -4, -6, -3, -.32, 0, causeway=True)
    for z in (-5.75, -3.25):
        arcade = Voids(0)
        for i in (-2, 0, 2):
            arcade.arch(i, .75, 0, 1.75, .22, f'walk:{z}:{i}', 'window_arch')
        c.run('inner_wall', 'x', -8, z, 8, 0, 3, .5, arcade)
    for i in range(10):
        c.arch_head('inner_wall', 'z', -4.5, -11.6+.8*i, .8, 1, 3, .35,
                    voussoir_role='chamber_wedge', ward_bed=i)
    c.slab('light_sill', -12, -4, -6, -3, 4.35, 4.55)

    for s in (-1, 1):
        lights = Voids(0)
        if s < 0:
            lights.arch(-4.5, .9, 0, 2, .26, 'maurice:door', 'door_arch')
        for z in (-4, 0, 4):
            for u in (-.6, .6):
                lights.arch(z+u, .41, 4.3, 6.1, .17, f'light:{s}:{z+u}', 'window_arch')
        c.run('keep_wall', 'z', 0, s*3.5, 12, 0, 7, 1, lights)
        for z in (-6, -2, 2, 6):
            c.run('portal_shaft', 'z', z, s*2.87, .45, 0, 7, .26)
            c.ashlar('light_sill', (s*2.78, 6.82, z), (.44,.36,.61))
        end = Voids(0)
        for i in (-1, 0, 1):
            end.arch(i*1.42, .48, 4.6, 7.8-abs(i), .21, f'east:{s}:{i}', 'window_arch')
        c.run('keep_wall', 'x', 0, s*6.5, 8, 0, 10.5, 1, end)
        c.profile_wall('keep_wall', [(-4,10.5),(4,10.5),(0,14)], 'x', s*6.5, 1)
        c.roof_plane('tower_roof', [(s*4.35,10.35,-7.35),(s*4.35,10.35,7.35),
                                    (0,14.2,7.35),(0,14.2,-7.35)], rafter='roof_rafter')
    for i in range(24):
        c.arch_head('keep_wall', 'x', 0, -5.75+.5*i, .5, 3, 7, .5, vault='chapel', bay=i)
    # Project crossed ribs onto the intrados of each four-metre barrel bay.
    for z in (-4, 0, 4):
        for s in (-1, 1):
            for i in range(20):
                c.mesh('chamber_wedge', hull([(r*cos(t), 7+r*sin(t), z+s*1.92*cos(t)+d)
                       for t in (pi*i/20, pi*(i+1)/20) for r in (2.74,3) for d in (-.1,.1)]),
                       diagonal=(z,s,i))
        c.drum('light_sill', 0, z, 9.55, 9.99, .24, .38, sides=10)
    for i in range(3):
        c.slab('portal_shaft', -2, 2, 3.6+.32*i, 6, .16*i, .16*(i+1))
    for x in (-.85,.85):
        c.run('pilaster', 'x', x, 5, .44, .48, 1.33, .68)
    c.slab('light_sill', -1.32, 1.32, 4.55, 5.45, 1.33, 1.55)

    screen = Voids(0)
    screen.arch(0, 1, 0, 2.02, .26, 'loft', 'door_arch')
    c.run('inner_wall', 'x', 0, -3.25, 6, 0, 3.3, .5, screen)
    c.slab('wall_walk', -3, 3, -6, -3, 3.3, 3.6)
    c.run('parapet', 'x', -.75, -3.16, 4.5, 3.6, 4.45, .32)
    for i in range(18):
        h = .2*(i+1)
        c.ashlar('stair', (2.1,h/2,2.25-.3*i), (1.2,h,.3), loft_rise=i)
    c.shift(start, 13, -12.5)


def routes():
    yield Bounds((1,0,-17.4),(13.45,2,-16.6))
    yield Bounds((12.55,0,-17.4),(13.45,2,-9))
    yield Bounds((12.55,0,-10.1),(15.5,2,-9.2))
    for i in range(18):
        y, z = .2*(i+1), -10.1-.3*i
        yield Bounds((14.7,y,z-.3),(15.5,y+2,z))
    yield Bounds((14.7,3.6,-17),(15.5,5.6,-15.5))
    yield Bounds((11,3.6,-17),(15.5,5.6,-16.1))


def faults(boxes):
    near = [b for b in boxes if b.high[0]>1 and b.low[0]<16 and b.high[2]>-18 and b.low[2]<-9]
    for lane in routes():
        if not paved_below(lane, near) or any(lane.intersects(b) for b in near):
            yield lane
