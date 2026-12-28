"""Great Basin beehive charcoal kiln, built from inward-stepping stone courses."""
from math import asin, ceil, cos, pi, sin, sqrt, tau
import sys

import numpy as np

from .historic import _bond, hull, sector_mesh
from .schema import ArchitectInfo
from .sonnet import Poem, controls_for, form

ARCHITECT = ArchitectInfo('charcoalkiln', '1.0.0', 'Great Basin Charcoal Kiln Architect')
PRODUCT = STYLE = 'great-basin-beehive-charcoal-kiln'
VARIANTS = ('buff-sandstone-and-soot', 'grey-limestone-and-ash')
DRAFT = ('three-intakes', 'five-intakes')
BASE, DOOR, SPRING = .18, 1.40, 1.53
VENT_LOW, VENT_HIGH, VENT_WIDTH = .48, .70, .22
FRONT = -pi/2
KINDS = dict(hearth='foundation', shell='wall', door_dressing='wall', crown='roof')
DEFAULT_SUBSTANCE = 'sandstone'
FORMS = {PRODUCT: form(PRODUCT, 'Coursed beehive kiln with an arched loading mouth and low draft ports.',
                       (8., 6., 8.), VARIANTS, KINDS, lines={'draft': DRAFT},
                       size=dict(width=(6., 10.), height=(4.5, 7.5), depth=(6., 10.)),
                       ratios={'depth/width': (.95, 1.05), 'height/width': (.62, .92)})}
random_controls = controls_for(sys.modules[__name__])


class CharcoalKiln(Poem):
    module = sys.modules[__name__]
    SIZE = (4.5, 10.)

    def substance(self, role, kind):
        return "limestone" if self.variant == VARIANTS[1] else DEFAULT_SUBSTANCE

    def ports(self):
        count = 3 if self.line('draft') == DRAFT[0] else 5
        return [pi/3+i*(4*pi/3)/(count-1) for i in range(count)]

    def compose(self):
        grey = self.variant == VARIANTS[1]
        self.PALETTE = dict(shell=(139, 135, 122, 255) if grey else (168, 137, 101, 255),
                            door_dressing=(95, 92, 86, 255) if grey else (112, 89, 69, 255),
                            crown=(122, 119, 111, 255) if grey else (145, 116, 87, 255),
                            hearth=(104, 101, 94, 255) if grey else (122, 105, 87, 255))
        radius = self.w/2
        crown = self.h-.20
        spring = BASE+SPRING
        head = spring+DOOR/2
        shoulder = (.46*self.h)*self.vary('shoulder-datum', .06)
        stretch = self.d/self.w
        ports = self.ports()

        def outer(y):
            # Near-vertical lower body, then progressively larger offsets towards the cap.
            t = max(0., (y-shoulder)/(crown-shoulder))
            return radius-(radius-.64)*t**1.7

        def inner(y):
            return outer(y)-.47

        def mouth(y):
            rise = max(0., y-spring)
            return asin(sqrt(max(0., (DOOR/2)**2-rise**2))/inner(y)) if y < head else 0.

        def solid(role, y0, y1, r0, r1):
            bands = ceil(r0/.48)
            for band in range(bands):
                a, b = band/bands, (band+1)/bands
                count = 4*ceil(tau*b*r0/.56/4)
                for i in range(count):
                    angles = [FRONT+tau*k/count for k in (i, i+1)]
                    self.mesh(role, hull([(r*f*cos(v), y, stretch*r*f*sin(v))
                                          for y, r in ((y0, r0), (y1, r1))
                                          for f in (a, b) for v in angles]))

        solid('hearth', 0., BASE, radius, radius)
        solid('crown', crown, self.h, .64, .53)
        # The arch uses equal-angle divisions, giving a finer approximation near its apex.
        breaks = sorted({BASE, VENT_LOW, VENT_HIGH, spring, head, crown,
                         *(spring+DOOR/2*sin(pi*i/16) for i in range(1, 8))})
        course = 0
        for low, high in zip(breaks, breaks[1:]):
            for y0, y1 in _bond(low, high, ceil((high-low)/.23), False):
                def runs(y):
                    a = mouth(y)
                    band = .19/inner(y)
                    vent = asin(VENT_WIDTH/(2*inner(y)))
                    # Smoothly close the dressed surround into the masonry above the arch.
                    if low >= head:
                        return [('shell', 0., tau)]
                    markers = [a, a+band]
                    if low == VENT_LOW:
                        markers.extend(v for p in ports for v in (p-vent, p+vent))
                    markers.extend((tau-a-band, tau-a))
                    return [(('door_dressing' if i in (0, len(markers)-2) else 'shell'), l, r)
                            for i, (l, r) in enumerate(zip(markers, markers[1:]))
                            if low != VENT_LOW or i not in range(2, 2+2*len(ports), 2)]

                for (role, a, b), (_, c, d) in zip(runs(y0), runs(y1)):
                    count = ceil(max((b-a)*outer(y0), (d-c)*outer(y1))/.49)
                    for l, r in _bond(0., 1., count, course%2):
                        bottom = (FRONT+a+(b-a)*l, FRONT+a+(b-a)*r)
                        top = (FRONT+c+(d-c)*l, FRONT+c+(d-c)*r)
                        mesh = sector_mesh(0., 0., inner(y0), outer(y0), *bottom, y0, y1,
                                           inner(y1), outer(y1))
                        angles = np.repeat(np.linspace(*top, 3), 2)
                        radii = np.tile([outer(y1), inner(y1)], 3)
                        mesh.vertices[6:, 0] = radii*np.cos(angles)
                        mesh.vertices[6:, 2] = radii*np.sin(angles)
                        mesh.vertices[:, 2] *= stretch
                        self.mesh(role, mesh, course=course, construction='coursed-masonry')
                course += 1
        return self.document(dict(draft_ports=len(ports), mouth_width=DOOR,
                                  mouth_height=SPRING+DOOR/2, courses=course))


def build_document(request):
    return CharcoalKiln(request).compose()


def rule_checks(document, _form):
    kiln = CharcoalKiln(document.request)
    vents = []
    for p in document.placements:
        if p.role != 'shell':
            continue
        x, y, z = p.position
        if not y-p.dimensions[1]/2 < (VENT_LOW+VENT_HIGH)/2 < y+p.dimensions[1]/2:
            continue
        vertices = np.asarray(p.parameters['vertices'])*p.dimensions
        angles = np.arctan2((z+vertices[:, 2])*kiln.w/kiln.d, x+vertices[:, 0])
        for a in kiln.ports():
            delta = (angles-FRONT-a+pi)%tau-pi
            if delta.min() < -1e-6 and delta.max() > 1e-6 and np.ptp(delta) < pi:
                vents.append(p.id)
                break
    yield ('draft_clearance', not vents, 'The low draft port centres are clear.',
           'Masonry obstructs a low draft port.', vents)
