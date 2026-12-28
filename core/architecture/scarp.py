"""Dry moat, paired vaulted lifting houses and lowered drawbridge tackle."""
import numpy as np
import trimesh

from .grammar import Bounds, paved_below
from .historic import Voids


def chain(c, start, end, side, run):
    a = np.array(start)
    delta = np.subtract(end, a)
    length = np.linalg.norm(delta)
    count = round(length/.135)
    tangent = delta/length
    normal = np.cross(tangent, [0, 0, 1])
    normal /= np.linalg.norm(normal)
    for i in range(count):
        link = trimesh.creation.torus(.065, .014, major_sections=12, minor_sections=6)
        width = normal if i%2 else np.cross(tangent, normal)
        basis = np.array([tangent*1.45, width, np.cross(tangent, width)])
        link.vertices = link.vertices @ basis + a + (i+.5)/count*delta
        c.mesh('gate_chain', link, tackle=(side, run), link=i)


def lifting_houses(c):
    # Existing bridge banks end at -2; extend their footings down to the invert.
    c.ashlar('bridge_bed', (0, -4.2, -46), (76, .4, 7))
    for z, width, depth in ((-48.375, 3.8, 1.85), (-43, 6.4, 2), (-49.4, 10, .2)):
        c.ashlar('plinth', (0, -3, z), (width, 2, depth))
    for s in (-1, 1):
        x = 6.4*s
        c.ashlar('plinth', (x, -2, -43.9), (6.4, 4, 3.6))
        for start, stop, z, thickness in ((1.9, 38, -48.25, 1.6), (9.6, 38, -43.9, 3.6)):
            u = s*(start+stop)/2
            c.run('curtain_wall', 'x', u, z, stop-start, -4, -.24, thickness)
            c.run('light_sill', 'x', u, z, stop-start, -.24, 0, thickness+.18)
        for j in range(6):
            c.ashlar('pilaster', (s*(11+5*j), -2.3, -46.05), (1.3, 3.4, .7))
        slot = Voids(0)
        slot.arch(-1.45*s, .91, 1, 3.65, .3, f'chain:{s}', 'gate_arch')
        slot.arch(1.6*s, .32, 1.3, 2.8, .22, f'loop:{s}', 'window_arch')
        c.run('gate_tower', 'x', x, -45.35, 6.4, 0, 7, .7, slot)
        c.run('gate_tower', 'x', x, -42.45, 6.4, 0, 7, .7)
        for u in (3.55, 9.25):
            door = Voids(0)
            if u > 9:
                door.arch(0, .65, 0, 2, .24, f'winch:{s}', 'door_arch')
            c.run('gate_tower', 'z', -43.9, s*u, 2.2, 0, 4, .7, door)
            c.run('gate_tower', 'z', -43.9, s*u, 2.2, 4, 7, .7)
        for i in range(5):
            c.arch_head('keep_wall', 'x', x, -44.78+i*.44, .44, 2.5, 4, .5,
                        winch_vault=(s, i))
        c.slab('tower_deck', x-3.2, x+3.2, -45.7, -42.1, 7, 7.3)
        c.battlement(x-3.2, x+3.2, -45.7, -42.1, 7.3, .8, 1, .48)
        for radius, length, u in ((.12, 5, 6.4), (.32, .75, 6.7)):
            wheel = trimesh.creation.cylinder(radius, length, sections=24)
            wheel.apply_transform(trimesh.geometry.align_vectors([0, 0, 1], [1, 0, 0]))
            c.mesh('bridge_pin', wheel.apply_translation((s*u, 4.08, -44)), drum=s)
        chain(c, (s*1.025, .14, -47.7), (s*6.7, 4.4, -44), s, 'haul')
        chain(c, (s*6.7, 4.08, -43.68), (s*6.7, 3.55, -43.68), s, 'drop')
        c.add('bridge_socket', (s*6.7, 3, -43.68), (.86, 1.1, .84), weight=s)


def faults(boxes):
    local = [b for b in boxes if b.low[2] < -42 and b.high[2] > -49]
    for s in (-1, 1):
        for y, u, z, w, d, h in ((0, 8.1, -43.9, 2.9, 1, 2),
                                  (-4, 18.8, -46.9, 37, .8, 3)):
            lane = Bounds((s*u-w/2, y, z-d/2), (s*u+w/2, y+h, z+d/2))
            if not paved_below(lane, local) or any(lane.intersects(b) for b in local):
                yield lane
        # Free travel beneath each suspended stone and through its lifting slit.
        for u, z, w, d, h in ((6.7, -43.68, .86, .84, 2.45), (4.95, -45.35, 1.5, .7, 2.2)):
            shaft = Bounds((s*u-w/2, 1.01, z-d/2), (s*u+w/2, h, z+d/2))
            if any(shaft.intersects(b) for b in local):
                yield shaft
