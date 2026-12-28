"""Cathedral tower bell frame: oak trestles and individually hung bronze bells."""
from collections import Counter
from math import ceil, hypot, pi
import sys

import trimesh

from .historic import Composer, number, oriented_profile
from .schema import ArchitectInfo
from .sonnet import form, roll, verse

ARCHITECT = ArchitectInfo('bellframe', '1.0.0', 'Gothic Oak Bell Frame Architect')
PRODUCT = STYLE = 'gothic-oak-bell-frame'
SIZE = {'width': (3.6, 8.4), 'height': (2.9, 4.8), 'depth': (2.5, 4.1)}
VARIANTS = ('limestone-and-oak', 'sandstone-and-dark-oak')
PEALS = ('even-peal', 'graded-peal')
KINDS = dict(footing='wall', sill='beam', post='beam', cap='beam', bearer='beam',
             brace='beam', bearing='metal', headstock='beam', journal='metal', bell='ornament')
FORMS = {PRODUCT: form(PRODUCT, 'Braced oak tower frame carrying a row of hollow bronze bells.',
                       (5.8, 3.6, 3.2), VARIANTS, KINDS, size=SIZE, lines={'peal-layout': PEALS})}


class BellFrame(Composer):
    module = sys.modules[__name__]
    SIZE = (2.5, 8.4)
    TIMBER_KINDS = frozenset({'beam'})

    def layout(self):
        for key, value in zip(SIZE, (self.w, self.h, self.d)):
            number(value, key, *SIZE[key])
        span = self.w - .56
        bays = max(2, ceil(span/(2.38*self.vary('bay-gauge', .065))))
        frames = tuple(span*(i/bays-.5) for i in range(bays+1))
        axle = self.h-.53
        graded = verse(self.request)['peal-layout'] == 'graded-peal'
        gauge = min(.72, (span/bays-.38)/2)*self.vary('bell-gauge', .035)
        radii = tuple(gauge*(1-.32*i/(bays-1) if graded else 1) for i in range(bays))
        return frames, axle, radii

    def substance(self, role, kind):
        if role == 'footing':
            return 'limestone' if self.variant == VARIANTS[0] else 'sandstone'
        if role == 'bell':
            return 'bell-bronze'
        return 'wrought-iron' if kind == 'metal' else 'oak'

    def compose(self):
        frames, axle, radii = self.layout()
        light = self.variant == VARIANTS[0]
        self.PALETTE = dict(beam=(116, 84, 54, 255) if light else (78, 52, 38, 255),
                            footing=(190, 181, 158, 255) if light else (181, 138, 101, 255),
                            metal=(58, 57, 54, 255), bell=(119, 86, 49, 255))
        edge, side = self.w/2, self.d/2-.26
        for sign in (-1, 1):
            z = sign*side
            self.ashlar('footing', (0, .16, z), (self.w, .32, .52), axis='x')
            self.member('sill', -edge, edge, .32, .56, z-.13, z+.13, side=sign)
            for i, x in enumerate(frames):
                self.member('post', x-.12, x+.12, .56, self.h-.22, z-.12, z+.12,
                            frame=i, side=sign)
            # Mirror the slope on the opposite long face. Ends seat into sill and post.
            for i, (a, b) in enumerate(zip(frames, frames[1:])):
                if sign < 0:
                    a, b = b, a
                rise = self.h-.85
                scale = .08/hypot(rise, b-a)
                dx, dy = rise*scale, (a-b)*scale
                points = [(a-dx, .54-dy), (b-dx, .54+rise-dy),
                          (b+dx, .54+rise+dy), (a+dx, .54+dy)]
                self.mesh('brace', oriented_profile(points, .15, 'x', 0, z), bay=i, side=sign)
        for i, x in enumerate(frames):
            self.member('cap', x-.14, x+.14, self.h-.22, self.h, -side-.12, side+.12, frame=i)
            self.member('bearer', x-.12, x+.12, axle-.29, axle-.10, -side-.12, side+.12, frame=i)
            self.member('bearing', x-.10, x+.10, axle-.10, axle+.08, -.09, .09, frame=i)
        for i, (a, b, r) in enumerate(zip(frames, frames[1:], radii)):
            mid = (a+b)/2
            half = .65*r
            self.member('headstock', mid-half, mid+half, axle-.10, axle+.13, -.11, .11, bay=i)
            for sign, end in ((-1, a), (1, b)):
                inner = mid+sign*(half-.02)
                shaft = trimesh.creation.cylinder(radius=.045, sections=16,
                    segment=((inner, axle, 0), (end, axle, 0)))
                self.mesh('journal', shaft, bay=i, side=sign)
            # A closed section from outer shoulder to inner crown leaves the mouth open.
            section = [(0, 1.48), (.34, 1.48), (.42, 1.32), (.50, .82), (.65, .34),
                       (1, .08), (1, 0), (.82, 0), (.57, .31), (.41, .78),
                       (.30, 1.30), (0, 1.30), (0, 1.48)]
            bell = trimesh.creation.revolve([(u*r, v*r) for u, v in reversed(section)], sections=48)
            bell.apply_transform(trimesh.transformations.rotation_matrix(-pi/2, (1, 0, 0)))
            bell.apply_translation((mid, axle-.10-1.48*r, 0))
            self.mesh('bell', bell, bay=i)
        return self.document({'bell_bays': len(radii), 'lip_diameters': [2*r for r in radii],
                              'axle_height': axle, 'bracing': 'opposed longitudinal braces'})


def build_document(request):
    return BellFrame(request).compose()


def random_controls(product, rng):
    return roll(FORMS[product], rng)


def substances_for(form):
    return {'limestone', 'sandstone', 'oak', 'wrought-iron', 'bell-bronze'}


def rule_checks(document, form):
    model = BellFrame(document.request)
    frames, axle, radii = model.layout()
    for name, roles, axis, count in (
        ('trestles', {'post', 'cap', 'bearer', 'bearing'}, 'frame', len(frames)),
        ('hangings', {'bell', 'headstock', 'journal', 'brace'}, 'bay', len(radii)),
    ):
        parts = [p for p in document.placements if p.role in roles]
        expected = Counter((role, i, side) for role in roles for i in range(count)
                           for side in ((-1, 1) if role in {'post', 'journal', 'brace'} else (None,)))
        actual = Counter((p.role, p.parameters.get(axis), p.parameters.get('side')) for p in parts)
        yield (f'bellframe_{name}', actual == expected, f'All {name} are complete.',
               f'Missing or duplicate members in {name}.', [p.id for p in parts])
    clipped = []
    for p in document.placements:
        if p.role != 'bell':
            continue
        i = p.parameters.get('bay')
        if not isinstance(i, int) or not 0 <= i < len(radii):
            clipped.append(p.id)
            continue
        x, y, z = p.position
        w, h, d = p.dimensions
        if (x-w/2 <= frames[i]+.12 or x+w/2 >= frames[i+1]-.12
                or abs(z)+d/2 >= model.d/2-.38
                or y-h/2 <= .56 or abs(y+h/2-(axle-.10)) > 1e-6):
            clipped.append(p.id)
    yield ('bellframe_static_clearance', not clipped, 'Bells hang clear within their bays.',
           'A bell intersects the frame or is displaced from its headstock.', clipped)
