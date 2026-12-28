"""Eiderstedt Haubarg: a four-post hay core under a steep hipped roof."""
from math import ceil
import sys

import numpy as np

from .historic import _bond, hull
from .schema import ArchitectInfo
from .sonnet import Poem, controls_for, form

ARCHITECT = ArchitectInfo('haubarg', '1.0.0', 'Eiderstedt Haubarg Architect')
PRODUCT = STYLE = 'eiderstedt-haubarg'
SIZE = dict(width=(10, 16), height=(9, 14), depth=(13, 20))
VARIANTS = ('red-brick-and-golden-reed', 'brown-brick-and-silver-reed')
PROFILES = ('south-wagon-entry', 'north-wagon-entry')
KINDS = dict(pad='foundation', brick='wall', lintel='beam', post='column',
             tie='beam', brace='beam', purlin='beam', upper_post='column', hip='beam', rafter='beam', reed='roof')
DEFAULT_SUBSTANCE = 'oak'
SUBSTANCES = dict(pad='granite', brick='fired-clay-brick', reed='thatch')
FORMS = {PRODUCT: form(PRODUCT, 'A brick farmstead around a four-post hay core beneath a reed hip.',
                       (12, 11, 16), VARIANTS, KINDS, size=SIZE,
                       lines={'entry': PROFILES})}
DOOR, HEAD = 2.8, 2.75


class Haubarg(Poem):
    module = sys.modules[__name__]
    SIZE = (9, 20)

    def layout(self):
        x, z = self.w/2, self.d/2
        eave = 3.48*self.vary('wall-plate', .035)
        ridge = z*.29*self.vary('ridge-length', .16)
        entry = 1 if self.line('entry') == PROFILES[0] else -1
        return x, z, eave, ridge, entry

    def compose(self):
        x, z, eave, ridge, entry = self.layout()
        dark = self.variant == VARIANTS[1]
        self.PALETTE = dict.fromkeys(KINDS, (89, 58, 38, 255)) | dict(
            pad=(126, 122, 113, 255), reed=(134, 126, 103, 255) if dark else (174, 139, 81, 255))
        brick = (112, 65, 53) if dark else (161, 78, 53)
        a, b = x-.52, z-.52
        skin, plate = .28, eave+.24

        # The brick perimeter is separate from the tall inland oak frame.
        for axis, side, radius, span in [('z', s, b, a) for s in (-1, 1)] + [
                ('x', s, a, b-skin) for s in (-1, 1)]:
            inner, outer = sorted((side*radius, side*(radius-skin)))

            def wall(role, u, v, lo, hi, **tags):
                bounds = (u, v, lo, hi, inner, outer) if axis == 'z' else (inner, outer, lo, hi, u, v)
                self.member(role, *bounds, axis=axis, side=side, **tags)

            wagon = axis == 'z' and side == entry
            holes = [(-DOOR/2, DOOR/2, 0., HEAD)] if wagon else []
            count = max(2, ceil(2*span/2.65))
            for i in range(count):
                c = -span+(i+.5)*2*span/count
                if not wagon or abs(c) > DOOR/2+.66:
                    holes.append((c-.34, c+.34, 1.44, 2.18))
            holes.sort()
            for u, v, _, hi in holes:
                wall('lintel', u-.11, v+.11, hi, hi+.14)
            bands = sorted({0., plate, *(y for _, _, lo, hi in holes for y in (lo, hi, hi+.14))})
            course = 0
            for lo, hi in zip(bands, bands[1:]):
                gaps = [(u-.11, v+.11) if lo >= top else (u, v)
                        for u, v, base, top in holes if base <= lo < top+.14]
                for y0, y1 in _bond(lo, hi, ceil((hi-lo)/.105), False):
                    for start, end in zip([-span]+[v for _, v in gaps], [u for u, _ in gaps]+[span]):
                        for u, v in _bond(start, end, ceil((end-start)/.37), course%2):
                            shade = self.pick(f'{axis}:{side}:{course}:{u}', (-11, -5, 0, 4, 9))
                            self.PALETTE['brick'] = tuple(c+shade for c in brick)+(255,)
                            wall('brick', u, v, y0, y1, course=course)
                    course += 1

        def timber(role, p, q, width):
            # Square section normal to the timber axis.
            vec = np.subtract(q, p)
            u = np.cross(vec, (0., 1., 0.))
            u *= width/2 / np.linalg.norm(u)
            v = np.cross(vec, u)
            v *= width/2 / np.linalg.norm(v)
            self.mesh(role, hull([t+i*u+j*v for t in map(np.asarray, (p, q))
                                  for i in (-1, 1) for j in (-1, 1)]))

        px, pz = x*.46, ridge
        tie = eave+(self.h-eave)*.43
        pitch = (self.h-eave)/x
        purlin_top = self.h-pitch*px-.22*np.hypot(1, pitch)
        for s in (-1, 1):
            self.member('purlin', s*px-.12, s*px+.12, purlin_top-.24, purlin_top-pitch*.12,
                        -pz-.17, pz+.17)
            self.member('tie', -px-.17, px+.17, tie-.30, tie, s*pz-.14, s*pz+.14)
            self.member('tie', s*px-.14, s*px+.14, tie-.30, tie, -pz+.14, pz-.14)
            for t in (-1, 1):
                u, v = s*px, t*pz
                self.member('pad', u-.28, u+.28, 0, .22, v-.28, v+.28)
                self.member('post', u-.16, u+.16, .22, tie-.28, v-.16, v+.16)
                self.member('upper_post', u-.13, u+.13, tie, purlin_top-.23, v-.13, v+.13)
                timber('brace', (u, tie-1.26, v), (u-s*.99, tie-.20, v), .16)
                timber('brace', (u, tie-1.26, v), (u, tie-.20, v-t*.99), .16)
                timber('hip', (s*(x-.21), eave-.23, t*(z-.21)),
                       (0, self.h-.37, t*ridge), .18)
            self.roof_plane('reed', [(s*x,eave,-z),(s*x,eave,z),(0,self.h,ridge),(0,self.h,-ridge)],
                            thickness=.22, course=.46, piece=.84, rafter='rafter', face=f'long-{s}')
            self.roof_plane('reed', [(-x,eave,s*z),(x,eave,s*z),(0,self.h,s*ridge)],
                            thickness=.22, course=.46, piece=.84, rafter='rafter', face=f'hip-{s}')
        return self.document(dict(core_posts=4, wagon_entry_side=entry, wagon_opening=[DOOR, HEAD]))


def build_document(request):
    return Haubarg(request).compose()


random_controls = controls_for(sys.modules[__name__])


def rule_checks(document, form):
    x, z, _, ridge, entry = Haubarg(document.request).layout()
    posts = [(p.position[0], p.position[2]) for p in document.placements if p.role == 'post']
    expected = {(s*x*.46, t*ridge) for s in (-1, 1) for t in (-1, 1)}
    yield ('haubarg_four_post_core', len(posts) == 4 and set(posts) == expected,
           'Four oak posts define the central hay bay.', 'The four-post hay frame is incomplete.', [])
    blocked = [p.id for p in document.placements if p.role in ('brick', 'lintel')
               and entry*p.position[2]+p.dimensions[2]/2 > z-.53
               and abs(p.position[0])-p.dimensions[0]/2 < DOOR/2-1e-7
               and p.position[1]-p.dimensions[1]/2 < HEAD-1e-7]
    yield ('haubarg_wagon_opening', not blocked, 'The wagon entry is clear.',
           'A wall member obstructs the wagon entry.', blocked)
    faces = {p.parameters.get('face') for p in document.placements if p.role == 'reed'}
    yield ('haubarg_four_roof_faces', faces == {'long--1', 'long-1', 'hip--1', 'hip-1'},
           'The reed roof has both hips and both long faces.', 'A roof face is missing.', [])
