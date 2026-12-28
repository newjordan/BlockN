"""Kerala padippura: a roofed entrance with deep eaves over laterite walls."""
from math import ceil
import sys

from .historic import Composer, hull, number
from .schema import ArchitectInfo
from .sonnet import form, roll, verse

ARCHITECT = ArchitectInfo('padippura', '1.0.0', 'Kerala Padippura Architect')
PRODUCT = STYLE = 'kerala-hipped-padippura'
SIZE = dict(width=(3.6, 5.4), height=(4.8, 6.6), depth=(6., 9.))
VARIANTS = ('exposed-laterite', 'limewashed-laterite')
PROFILES = ('deep-eaves', 'wide-eaves')
KINDS = dict(wall='wall', plate='beam', tie='beam', rafter='beam',
             hip='beam', ridge='roof', tile='roof')
FORMS = {PRODUCT: form(PRODUCT, 'Kerala roofed compound entrance with an open passage.',
                       (4.6, 5.6, 7.), VARIANTS, KINDS, size=SIZE,
                       lines={'eave-profile': PROFILES})}
DEFAULT_SUBSTANCE = 'hardwood'


class Gate(Composer):
    module = sys.modules[__name__]
    SIZE = (3.6, 9.)
    TIMBER_KINDS = frozenset({'beam'})
    PALETTE = dict(wall=(151, 80, 56, 255),
                   beam=(86, 54, 35, 255), tile=(151, 66, 42, 255), ridge=(121, 54, 38, 255))

    def substance(self, role, kind):
        return {'wall': 'laterite',
                'tile': 'clay-roof-tile', 'ridge': 'clay-roof-tile'}.get(role, 'hardwood')

    def layout(self):
        for key, value in zip(SIZE, (self.w, self.h, self.d)):
            number(value, key, *SIZE[key])
        x, z = self.w/2, self.d/2
        overhang = .76 if verse(self.request)['eave-profile'] == PROFILES[0] else .99
        pitch = min(.98*self.vary('roof-pitch', .07), (self.h-2.77)/x)
        ridge_y = self.h-.085
        eave_y = ridge_y-pitch*x
        wall_outer = x-overhang
        wall_end = z-overhang
        plate_top = ridge_y-pitch*(wall_outer-.19)-.26
        return x, z, wall_outer, wall_end, ridge_y, eave_y, pitch, plate_top

    def compose(self):
        x, z, wall, end, top, eave, pitch, plate = self.layout()
        if self.variant == VARIANTS[1]:
            self.PALETTE = {**self.PALETTE, 'wall': (229, 216, 188, 255)}
        ridge = z-x  # equal pitches on all four slopes
        corners = [(-x,eave,-z), (x,eave,-z), (x,eave,z), (-x,eave,z)]
        a, b = (0,top,-ridge), (0,top,ridge)
        faces = [(corners[0],corners[1],a), (corners[1],corners[2],b,a),
                 (corners[2],corners[3],b), (corners[3],corners[0],a,b)]
        for side, face in enumerate(faces):
            self.roof_plane('tile', face, thickness=.048, course=.28, piece=.32,
                            rafter='rafter', spacing=.49, section=(.085,.18), slope=side)
        for i, corner in enumerate(corners):
            peak = a if corner[2] < 0 else b
            self.mesh('hip', hull([(max(-x, min(x, u+du)), y-drop, v) for u,y,v in (corner,peak)
                                   for du in (-.09,.09)
                                   for drop in (.08,.28)]), corner=i)
        n = ceil(2*ridge/.31)
        for i in range(n):
            p, q = (-ridge+2*ridge*j/n for j in (i,i+1))
            self.mesh('ridge', hull([(u,y,v) for v in (p,q) for u,y in
                                    ((-.15,top-.16*pitch), (.15,top-.16*pitch), (0,self.h))]), unit='ridge_tile')

        wall_y = plate-.17
        for sign in (-1,1):
            lo, hi = sorted((sign*(wall-.38), sign*wall))
            self.ashlar('wall', ((lo+hi)/2, wall_y/2, 0), (.38,wall_y,2*end), axis='z')
            self.member('plate',lo+.06,hi-.06,wall_y,plate,-end,end)
        bays = ceil(2*ridge/1.8)
        for i in range(bays+1):
            v = -ridge+2*ridge*i/bays
            self.member('tie',-wall+.06,wall-.06,wall_y,plate,v-.08,v+.08,frame=i)
        return self.document(dict(roof_pitch=pitch, eave_overhang=x-wall, ties=bays+1,
                                  passage_width=2*(wall-.398), passage_height=wall_y))


def build_document(request):
    return Gate(request).compose()


def random_controls(product, rng):
    return roll(FORMS[product], rng)


def substances_for(form):
    return {'laterite', 'hardwood', 'clay-roof-tile'}


def rule_checks(document, form):
    expected = {p.id: p for p in build_document(document.request).placements}
    actual = {p.id: p for p in document.placements}
    bad = sorted(k for k in expected.keys() | actual.keys() if expected.get(k) != actual.get(k))
    yield ('padippura_members', not bad and len(actual) == len(document.placements),
           'The walls, open way, and hipped roof match the fitted layout.',
           'A gate member is missing, duplicated or altered.', bad)
