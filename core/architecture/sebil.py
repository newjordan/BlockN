"""Ottoman street sebil: a water-distribution kiosk with screened service bays."""
import sys
from math import ceil

from .historic import Composer, number
from .schema import ArchitectInfo
from .sonnet import form, roll, verse

ARCHITECT = ArchitectInfo('sebil', '1.0.0', 'Ottoman Street Sebil Architect')
PRODUCT = STYLE = 'ottoman-grilled-sebil'
SIZE = dict(width=(4.4, 7.), height=(4.1, 6.5), depth=(4.3, 6.7))
VARIANTS = ('cream-stone-and-lead', 'white-marble-and-copper')
PROFILES = ('square-lattice', 'tall-lattice')
KINDS = dict(floor='slab', masonry='wall', sill='slab', lintel='beam', cornice='entablature',
             grille='screen', decking='roof', rafter='beam', covering='roof', finial='ornament')
FORMS = {PRODUCT: form(PRODUCT, 'Ottoman street water kiosk with three screened serving fronts.',
                       (5.4, 5., 5.2), VARIANTS, KINDS, size=SIZE,
                       lines={'grille-pattern': PROFILES})}


class Sebil(Composer):
    module = sys.modules[__name__]
    SIZE = (4.1, 7.)

    def substance(self, role, kind):
        copper = self.variant == VARIANTS[1]
        return {'covering': 'copper-sheet' if copper else 'lead-sheet', 'finial': 'copper-sheet',
                'rafter': 'oak', 'decking': 'oak', 'lintel': 'oak', 'grille': 'wrought-iron'}.get(role, 'marble' if copper else 'limestone')

    def compose(self):
        for key, value in zip(SIZE, (self.w, self.h, self.d)):
            number(value, key, *SIZE[key])
        copper = self.variant == VARIANTS[1]
        stone = (231, 225, 211, 255) if copper else (196, 175, 138, 255)
        self.PALETTE = dict.fromkeys(KINDS, stone)
        self.PALETTE.update(covering=(62, 115, 102, 255) if copper else (81, 92, 105, 255),
                            rafter=(88, 58, 36, 255), decking=(110, 77, 47, 255),
                            lintel=(92, 58, 36, 255), grille=(49, 47, 42, 255), finial=(132, 88, 44, 255))
        x, z = self.w/2, self.d/2
        wx, wz = x-.52, z-.52
        eave = self.h-min(.32*self.h, 1.62)*self.vary('roof-rise', .08)
        head = eave-.46
        sill, floor, thick = .98, .14, .28
        module = .155 if verse(self.request)['grille-pattern'] == PROFILES[0] else .24
        front_span = 0.

        # Full-width front/back skins take the corner stones; returns fit between them.
        for side, axis, sign in (('front', 'x', -1), ('rear', 'x', 1),
                                 ('left', 'z', -1), ('right', 'z', 1)):
            run, cross = (wx, wz) if axis == 'x' else (wz-thick, wx)
            outer = sign*cross
            inner = outer-sign*thick
            entry = side == 'rear'
            span = .54 if entry else min(run-.33, run*.65*self.vary('service-span', .08))
            if side == 'front':
                front_span = span

            def part(role, a, b, low, high, c, d, coursed=False, **tags):
                u, v = sorted((c, d))
                bounds = (a, b, low, high, u, v) if axis == 'x' else (u, v, low, high, a, b)
                if coursed:
                    l, r, bot, top, n, f = bounds
                    self.ashlar(role, ((l+r)/2, (bot+top)/2, (n+f)/2),
                                (r-l, top-bot, f-n), axis=axis, face=side)
                else:
                    self.member(role, *bounds, face=side, **tags)

            for a, b in ((-run, -span), (span, run)):
                part('masonry', a, b, floor, head, inner, outer, coursed=True)
            if not entry:
                part('masonry', -span, span, floor, sill-.105, inner, outer, coursed=True)
                sill_run = span+.04
                units = ceil(2*sill_run/.75)
                for j in range(units):
                    a, b = (-sill_run+2*sill_run*i/units for i in (j, j+1))
                    part('sill', a, b, sill-.105, sill, inner, outer+sign*.105)
                inset = outer-sign*.075
                columns, rows = ceil(2*span/.15), ceil((head-sill)/module)
                for k in range(1, columns):
                    u = -span+2*span*k/columns
                    part('grille', u-.011, u+.011, sill, head, inset-.013, inset+.013, bar='upright')
                for k in range(1, rows):
                    y = sill+(head-sill)*k/rows
                    part('grille', -span, span, y-.01, y+.01, inset-.028, inset-.008, bar='rail')
            bearing = span+.16
            part('lintel', -bearing, bearing, head, head+.19, inner, outer)
            for a, b in ((-run, -bearing), (bearing, run)):
                part('masonry', a, b, head, head+.19, inner, outer, coursed=True)
            for k, projection in enumerate((.045, .11, .18)):
                # Return bands meet the front/back bands without crossing the corners.
                length = wx+projection if axis == 'x' else run
                count = ceil(2*length/.62)
                for j in range(count):
                    a, b = (-length+2*length*i/count for i in (j, j+1))
                    part('cornice', a, b, head+.19+k*.09, head+.28+k*.09,
                         inner, outer+sign*projection)

        self.ashlar('floor', (0, floor/2, 0), (2*wx, floor, 2*wz))
        corners = [(-x,-z), (x,-z), (x,z), (-x,z)]
        knee = eave+.21*(self.h-eave)
        apex = self.h-.27
        for i, (a, b) in enumerate(zip(corners, corners[1:]+corners[:1])):
            ca, cb = ((p*.66, knee, q*.66) for p, q in (a, b))
            for band, polygon in enumerate([[(a[0],eave,a[1]), (b[0],eave,b[1]), cb, ca],
                                            [ca, cb, (0,apex,0)]]):
                self.roof_plane('covering', polygon, thickness=.0015, course=.38, piece=.72,
                                face=i, band=band)
                deck = [(u,y-.002,v) for u,y,v in polygon]
                self.roof_plane('decking', deck, thickness=.028, course=.24, piece=1.65,
                                rafter='rafter', spacing=.48, section=(.07,.135), face=i, band=band)
        self.lathe('finial', 0, 0, [(apex-.04,.12), (apex+.025,.095), (apex+.12,.045),
                                    (apex+.18,.072), (self.h,.007)])
        return self.document(dict(grille_faces=3, front_opening=2*front_span,
                                  rear_clearance=(1.08, head-floor), eave_height=eave))


def build_document(request):
    return Sebil(request).compose()


def random_controls(product, rng):
    return roll(FORMS[product], rng)


def substances_for(form):
    return {'limestone', 'marble', 'lead-sheet', 'copper-sheet', 'oak', 'wrought-iron'}


def rule_checks(document, form):
    expected = {p.id: p for p in build_document(document.request).placements}
    actual = {p.id: p for p in document.placements}
    bad = sorted(k for k in expected.keys() | actual.keys() if expected.get(k) != actual.get(k))
    yield ('sebil_members', not bad and len(actual) == len(document.placements),
           'Stonework, screens and roof match the fitted kiosk.',
           'A kiosk member is missing, duplicated or altered.', bad)
