"""Open octagonal west needles: eight raking arrises tied by lancet belts."""
import math
import numpy as np
import trimesh
from .masonry import MAX_COURSE


def levels(c):
    english = c.variant == 'early-english'
    base = c.h * (.69 if english else 1-c.spire_ratio) + .5*c.t
    # Preserve the English crossing's primacy.
    apex = c.h * (.88 if english else 1) - c.t
    tiers = {'early-english': 3, 'high-gothic': 4, 'rayonnant': 5}[c.variant]
    return base, apex, np.linspace(0, (apex-base)*.87, tiers+1)


def needle(c, x, z, *, elevation=None, radius=None):
    from .cathedral import pointed_arc, cusped_loop
    base, apex, beds = elevation if elevation is not None else levels(c)
    height = apex-base
    radius = c.w*.081 if radius is None else radius
    center = np.array([x, base, z])
    up = np.array([0., 1., 0.])
    def reach(y):
        return radius*(1-.94*y/height)

    for facet in range(8):
        angle = facet*math.pi/4
        normal = np.array([math.cos(angle), 0., math.sin(angle)])
        tangent = np.cross(normal, up)
        radial = normal*math.cos(math.pi/8) + tangent*math.sin(math.pi/8)
        def edge(y):
            return center + y*up + radial*reach(y)

        def face(u, y):
            return center + y*up + reach(y)*(normal*math.cos(math.pi/8) + u*tangent*math.sin(math.pi/8))

        info = dict(register='needle', facet=facet, tower=x)
        # Horizontal beds, not butt joints normal to a sloped tube.
        cuts = np.linspace(0, beds[-1], math.ceil(beds[-1]/MAX_COURSE)+1)
        for k,(lo,hi) in enumerate(zip(cuts,cuts[1:])):
            verts = [edge(y) + c.t*(.42-.22*y/height)*np.array([math.cos(a),0,math.sin(a)])
                     for y in (lo,hi) for a in np.arange(8)*math.pi/4]
            c.mesh('spire', trimesh.Trimesh(vertices=verts).convex_hull, course=k, **info)
        for j,y in enumerate(beds):
            gauge = c.t*(.29-.14*y/height)
            c.rib('spire_rib', [face(-1,y), face(1,y)], gauge, motif='belt', tier=j, **info)
            if j == len(beds)-1:
                break
            gap = beds[j+1]-y
            for fraction in (.24,.75):
                p = edge(y+gap*fraction)
                c.rib('spire_rib', [p, p+gauge*(3*radial+up), p+gauge*(3*radial+3*up),
                                     p+gauge*(2*radial+3.4*up)], gauge*.78, motif='crocket', **info)
            arc = pointed_arc(1, 1.6, 6)
            path = [face(u,y+gap*(.42+.56*v/1.6)) for u,v in arc]
            c.rib('spire_rib', path, gauge*.8, motif='lancet', tier=j, **info)
            if c.variant == 'rayonnant':
                foil = cusped_loop(.84, .21, lobes=4)
                c.rib('spire_rib', [face(u,y+gap*(.22+v)) for u,v in foil],
                      gauge*.53, True, motif='foil', tier=j, **info)
    c.spire(x,base+beds[-1],z,2*reach(beds[-1]),height-beds[-1])


def pierced(c, boxes):
    """Conservative clear sightlines through opposing lancets, even after export."""
    base, _, beds = levels(c)
    low, high = np.asarray(boxes).transpose(1,0,2)
    for x in (-.253*c.w,.253*c.w):
        for a,b in zip(beds,beds[1:]):
            point = [x, base+a+.52*(b-a), c.front+.097*c.w]
            for span in ([.09*c.w,.025,.025],[.025,.025,.09*c.w]):
                if ((low < np.add(point,span)) & (high > np.subtract(point,span))).all(1).any():
                    return False
    return True
