"""Radiating chevet: a keyed diaphragm and a conch sharing one spring line."""
from math import ceil, cos, sin, pi

import numpy as np
import trimesh

from core.architectural_geometry import extrude_profile
from .masonry import MAX_COURSE


def chapel(c, bay, x, z, angle, width):
    t = c.t
    outer = width*.40
    inner = outer - t*.78
    spring = c.b + c.h*.086
    sill = spring + outer + .42*t
    turn = trimesh.transformations.rotation_matrix(angle, [0, 1, 0])
    turn[:3, 3] = x, 0, z
    tag = dict(register='radiant', bay=bay)

    def place(mesh, unit, role='nave_arcade', **kw):
        c.mesh(role, mesh.apply_transform(turn), unit=unit, **tag, **kw)

    def wall(points):
        c.plate('wall_spandrel', points, t, x, 0, z, angle, **tag)

    for side in [-1, 1]:
        a, b = sorted([side*inner, side*width/2])
        wall([(a,c.b),(b,c.b),(b,spring),(a,spring)])
        a, b = sorted([side*outer, side*width/2])
        wall([(a,spring),(b,spring),(b,c.aisle_h),(a,c.aisle_h)])
    c.window('apse_window', x, sill, z, 2*outer, c.aisle_h-sill, t*.86, angle, **tag)
    # Leave a single key spanning the two central half-segments.
    n = max(8, ceil(pi*outer/(2*MAX_COURSE)))
    def arc(r, i):
        a = pi*i/(2*n)
        return r*cos(a), spring+r*sin(a)

    for i in range(2*n):
        a, b = arc(outer,i), arc(outer,i+1)
        wall([a,b,(b[0],sill),(a[0],sill)])
        if i == n:
            continue
        j = i+2 if i == n-1 else i+1
        profile = [arc(outer,k) for k in range(i,j+1)] + [arc(inner,k) for k in range(j,i-1,-1)]
        place(extrude_profile(profile,t), 'key' if j-i == 2 else 'wedge')

    if c.claritas and bay == c.apse_sides//2:
        if c.chasse:
            from .chasse import extend
        elif c.orfevre:
            from .orfevre import extend
        elif c.vitrail:
            from .vitrail import extend
        elif c.vigiles:
            from .vigiles import extend
        elif c.havre:
            from .havre import extend
        elif c.mortuaire:
            from .mortuaire import extend
        elif c.feretory:
            from .feretory import extend
        else:
            from .claritas import extend
        extend(c, z+t/2, outer)
        return

    if c.lady_chapel and bay == c.apse_sides//2:
        from .lady_chapel import extend
        extend(c, z+t/2, outer)
        return

    # The diameter lies flush against the outside face of the diaphragm.
    def point(r, y, i):
        a = pi*i/16
        return r*cos(a), y, t/2+r*sin(a)

    beds = np.linspace(c.b, spring, max(9, 1+ceil((spring-c.b)/MAX_COURSE)))
    for i in range(16):
        for k,(lo,hi) in enumerate(zip(beds,beds[1:])):
            light = i in (2,5,7,8,10,13) and 2 <= k < len(beds)-2
            radii = (inner+.31*t,inner+.39*t) if light else (inner,outer)
            mesh = trimesh.convex.convex_hull([point(r,y,j) for r in radii
                                               for y in (lo,hi) for j in (i,i+1)])
            place(mesh, 'light' if light else 'drum', 'glazing' if light else 'apse_pier', course=k)
        # Deeper integral meridional ribs; all adjoining webs have common beds.
        rib = i in (1,4,6,9,11,14)
        for k in range(n):
            vertices = [point(*arc(r,l),j) for r in (inner-.28*t if rib else inner,outer)
                        for l in (k,k+1) for j in (i,i+1)]
            place(trimesh.convex.convex_hull(vertices), 'rib' if rib else 'web',
                  'vault_rib' if rib else 'vault_web', course=k, sector=i)


def entrances(c, boxes):
    """Sweep from ambulatory centerline through every chapel threshold."""
    from .grammar import Bounds, paved_below
    low = [Bounds(*b) for b in boxes if b[0][1] < c.b+2.1]
    for bay in range((c.apse_sides//2)%2, c.apse_sides, 2):
        a = (bay+.5)*pi/c.apse_sides
        for r in np.linspace(c.w*.234, c.outer+.014*c.w, 16):
            x, z = r*cos(a), c.back+r*sin(a)
            lane = Bounds((x-.35,c.b,z-.35),(x+.35,c.b+2.1,z+.35))
            if not paved_below(lane,low) or any(lane.intersects(b) for b in low):
                return False
    return True
