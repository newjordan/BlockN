"""Open timber shōrō with a suspended temple bell and an external striker."""
from math import pi
import sys

import trimesh

from .historic import Composer, hull, number
from .schema import ArchitectInfo
from .sonnet import form, roll, verse

ARCHITECT = ArchitectInfo('shoro', '1.0.0', 'Japanese Open Shōrō Architect')
PRODUCT = STYLE = 'japanese-open-shoro'
SIZE = dict(width=(4.2, 7.0), height=(4.8, 7.4), depth=(4.4, 7.6))
VARIANTS = ('dark-cedar-and-kawara', 'vermilion-and-kawara')
PROFILES = ('shallow-eave-kick', 'deep-eave-kick')
KINDS = dict(foot='foundation', post='column', tie='beam', bracket='beam',
             purlin='beam', rafter='beam', tile='roof', ridge='roof',
             hanger='metal', bell='ornament', striker='beam', rope='ornament')
FORMS = {PRODUCT: form(PRODUCT, 'Open Japanese temple belfry with a fixed bronze bell and suspended log.',
                       (5.6, 6., 6.2), VARIANTS, KINDS, size=SIZE,
                       lines={'eave-profile': PROFILES})}
DEFAULT_SUBSTANCE = 'cedar'
SUBSTANCES = dict(foot='granite', tile='clay-roof-tile', ridge='clay-roof-tile',
                  hanger='wrought-iron', bell='bell-bronze', rope='hemp-rope')


class Shoro(Composer):
    module = sys.modules[__name__]
    SIZE = (4.2, 7.6)

    def compose(self):
        for name in SIZE:
            number(getattr(self, name[0]), name, *SIZE[name])
        wood = (149, 46, 32, 255) if self.variant == VARIANTS[1] else (91, 61, 42, 255)
        self.PALETTE = dict.fromkeys(KINDS, wood)
        self.PALETTE.update(foot=(141, 137, 127, 255), tile=(70, 78, 85, 255),
                            ridge=(57, 63, 71, 255), bell=(77, 97, 82, 255),
                            hanger=(50, 51, 52, 255), rope=(170, 136, 85, 255))
        x, z = self.w/2, self.d/2
        px, pz = x-.82, z-.76
        pitch = min(.73*self.vary('roof-pitch', .10), (self.h-3.10)/x)
        kick = .53 if verse(self.request)['eave-profile'] == PROFILES[1] else .77
        bend = x-.66
        peak = self.h-.13
        shoulder = peak-pitch*bend
        eave = shoulder-pitch*.66*kick
        beam_top = shoulder-.34
        for side in (-1, 1):
            for end in (-1, 1):
                u, v = side*px, end*pz
                self.mesh('foot', hull([(u+a*r, y, v+b*r)
                                        for r, y in ((.29, 0), (.215, .25))
                                        for a in (-1, 1) for b in (-1, 1)]))
                self.member('post', u-.15, u+.15, .25, beam_top, v-.15, v+.15)
                self.member('bracket', u-.31, u+.31, beam_top-.36, beam_top-.23, v-.23, v+.23)
            u = side*px
            self.member('purlin', u-.13, u+.13, beam_top-.24, shoulder-.13, -z+.19, z-.19)
            v = side*pz
            self.member('tie', -px-.22, px+.22, beam_top-.23, beam_top, v-.12, v+.12)
            levels = ((0, peak), (side*bend, shoulder), (side*x, eave))
            for slope, ((a, ay), (b, by)) in enumerate(zip(levels, levels[1:])):
                self.roof_plane('tile', [(a,ay,-z),(a,ay,z),(b,by,z),(b,by,-z)],
                                thickness=.055, course=.31, piece=.34, rafter='rafter',
                                spacing=.52, section=(.085,.145), side=side, slope=slope)
        self.slab('ridge', -.11, .11, -z, z, peak-.035, self.h, module=.48)
        # Longitudinal suspension beam bears on the two transverse ties.
        self.member('tie', -.14, .14, beam_top, beam_top+.25, -pz-.15, pz+.15)
        # Two short king posts carry the ridge purlin back to the tie frames.
        for end in (-1, 1):
            v = end*pz
            self.member('post', -.11, .11, beam_top+.25, peak-.27, v-.11, v+.11)
        self.member('purlin', -.11, .11, peak-.27, peak-.11, -z+.19, z-.19)
        r = .56*self.vary('bell-gauge', .14)
        crown = beam_top-.24
        lip = crown-1.75*r
        section = [(0,1.75),(.42,1.75),(.72,1.59),(.85,1.41),(.89,.55),
                   (.95,.14),(1,.10),(1,0),(.85,0),(.82,.52),(.74,1.39),
                   (.51,1.58),(0,1.58),(0,1.75)]
        bell = trimesh.creation.revolve([(a*r, b*r) for a,b in reversed(section)], sections=64)
        bell.apply_transform(trimesh.transformations.rotation_matrix(-pi/2, (1,0,0)))
        bell.apply_translation((0, lip, 0))
        self.mesh('bell', bell)
        self.member('hanger', -.085, .085, crown-.04, beam_top+.04, -.10, .10)
        log_y = lip+.27*r
        log_end = pz+.28
        self.mesh('striker', trimesh.creation.cylinder(radius=.095, sections=24,
                  segment=((0,log_y,r+.12),(0,log_y,log_end))))
        for v in (r+.27, log_end-.13):
            top = min(pz+.12, v)
            self.mesh('rope', trimesh.creation.cylinder(radius=.016, sections=10,
                      segment=((0,log_y,v),(0,beam_top+.025,top))))
        return self.document(dict(eave_height=eave, bell_lip=lip, bell_diameter=2*r,
                                  striker_gap=.12, post_centres=(2*px, 2*pz)))


def build_document(request):
    return Shoro(request).compose()


def random_controls(product, rng):
    return roll(FORMS[product], rng)


def substances_for(form):
    return {DEFAULT_SUBSTANCE, *SUBSTANCES.values()}


def rule_checks(document, form):
    expected = {p.id: p for p in build_document(document.request).placements}
    actual = {p.id: p for p in document.placements}
    changed = sorted(k for k in expected.keys() | actual.keys() if expected.get(k) != actual.get(k))
    yield ('shoro_member_fit', not changed and len(actual) == len(document.placements),
           'The roof framing and fixed-bell suspension match the generated layout.',
           'A belfry member is missing, displaced, duplicated or changed.', changed)
