"""Western photisterion: a through-font between two axial portals."""
from math import pi
import numpy as np
from .grammar import Bounds, paved_below
from .historic import hull


def plan(c):
    west = c.z0 - c.narthex - c.outer
    return west - 23, west


def raise_rotunda(c):
    z, west = plan(c)
    f = c.y_f
    centre = (0, z)
    # A square stylobate with a separately bedded marble pool.
    for role, low, high in [('platform', 0, f-.1), ('floor', f-.1, f)]:
        c.slab(role, -8, 8, z-8, z+8, low, high, 1,
               cutouts=[(-1, 1, z-3.2, z+3.2)])
    # Raised bema: two approach flights climb to the pool rim.
    rim = f+1.44
    for s in (-1, 1):
        c.ashlar('pier', (s*1.6, f+.72, z), (1.2, 1.44, 7.6), font='bema')
        c.ashlar('floor', (0, f+.72, z+s*3.5), (2, 1.44, .6), font='landing')
        for i in range(8):
            h = .18*(8-i)
            for x in (-.5, .5):
                c.add('floor', (x, f+h/2, z+s*(3.95+.3*i)), (1,h,.3), font='approach')
    bottom = f
    c.slab('floor', -1, 1, z-3.2, z+3.2, 0, bottom, 1, font='bed')
    for s in (-1, 1):

        for i in range(1, 9):
            height = .18*i
            for x in (-.5, .5):
                c.add('floor', (x, bottom+height/2, z+s*(.8+.3*(i-.5))),
                      (1, height, .3), font='step', course=i)
        for j in range(8):
            c.add('column_base', (s*1.2, rim+.12, z+.8*(j-3.5)), (.4,.24,.8), font='coping')

    # Keep door and clerestory cuts in separate lifts of the drum.
    lintel = c.line(5.6)
    doors = [(s*pi/2, f, 1.1, lintel-1.45, .35, f'font.{s}') for s in (-1, 1)]
    c.curved('choir_wall', centre, 8, f, lintel, doors, thick=1)
    for s in (-1, 1):
        for t in (-1, 1):
            c.ashlar('pier', (t*1.275, (f+lintel-1.45)/2, z+s*7.5),
                     (.35, lintel-1.45-f, 1), font='jamb')
    sill, base = c.line(7), c.line(12.5)
    lights = [(k*pi/8, sill, .54, base-c.pitch-.78, .24, f'pool.{k}') for k in range(16)]
    c.curved('choir_wall', centre, 8, lintel, base, lights, thick=1)
    for y in (sill, base):
        c.radial('cornice', centre, 8, 8.28, y-.3, y)
    c.dome('conch', centre, base, 8, .65, font='shell')
    top, cap = c.dome('deck', centre, base, 8.12, .12, font='lead')
    c.mesh('deck', hull([(cap*np.cos(q), y, z+cap*np.sin(q))
                          for q in np.arange(16)*pi/8 for y in (top, top+.16)]), font='seal')

    # Five paired arches carry a continuous barrel to the narthex.
    start = z+8
    c.slab('platform', -2, 2, start, west-c.e, 0, f-.1)
    c.slab('floor', -2, 2, start, west, f-.1, f)
    for s in (-1, 1):
        for j in range(5):
            v = start+3*j+1.5
            c.arch('window_arch', 'z', v, s*1.7, 1.16, f+2.3, .34,
                   f'walk.{s}.{j}', .6)
            for t in (-1, 1):
                c.ashlar('pier', (s*1.7, f+1.15, v+t*1.33), (.6, 2.3, .34), font='arcade')
    c.barrel('x', 0, start, west, 1.4, .6, spring=f+3.8, font='walk')


def faults(c, boxes):
    """Check actual paving and headroom through both doors and down into the pool."""
    z, west = plan(c)
    shift = -(west+c.z1+c.rb)/2
    z += shift
    f = c.y_f
    lanes = [(z-8, z-6.2, f), (z+6.2, west+shift+c.T+.5, f), (z-.8,z+.8,f)]
    for s in (-1, 1):
        landing = z+s*3.5
        lanes.append((landing-.3, landing+.3, f+1.44))
        for i in range(8):
            a = z+s*(3.95+.3*i)
            lanes.append((a-.15, a+.15, f+.18*(8-i)))
            v = z+s*(.95+.3*i)
            lanes.append((v-.15, v+.15, f+.18*(i+1)))
    lo, hi = np.asarray(boxes).transpose(1,0,2)
    for a,b,y in lanes:
        path = Bounds((-.36,y,a),(.36,y+2,b))
        ids = np.where(((lo<path.high)&(hi>np.array(path.low)-1e-5)).all(1))[0]
        near = [Bounds(lo[i],hi[i]) for i in ids]
        if not paved_below(path,near) or any(path.intersects(p) for p in near):
            yield path
