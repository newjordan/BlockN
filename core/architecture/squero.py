"""Venetian squero: an open timber boat shed above a canal slipway."""
from math import ceil
import sys

from .historic import Composer, _bond, hull, number
from .schema import ArchitectInfo
from .sonnet import form, roll, verse

ARCHITECT = ArchitectInfo('squero', '1.0.0', 'Venetian Squero Architect')
PRODUCT = STYLE = 'venetian-squero-boatyard'
SIZE = dict(width=(6., 10.), height=(5.6, 8.), depth=(10., 18.))
PROFILES = ('gentle-slip', 'steep-slip')
VARIANTS = ('weathered-pine-and-terracotta', 'tarred-pine-and-aged-clay')
KINDS = dict(slip='floor', plinth='wall', post='column', tie='beam', plate='beam',
             siding='wall', brace='beam', rafter='beam', tile='roof')
DEFAULT_SUBSTANCE = 'softwood'
SUBSTANCES = dict(slip='limestone', plinth='fired-clay-brick', tile='clay-roof-tile')
FORMS = {PRODUCT: form(PRODUCT, 'Open-front timber boat shed with a masonry launching slip.',
                       (8., 6., 14.), VARIANTS, KINDS, size=SIZE, lines={'slip': PROFILES})}


class Squero(Composer):
    module = sys.modules[__name__]
    SIZE = (5., 18.)

    def layout(self):
        w, h, d = [number(v, name, *SIZE[name]) for name, v in zip(SIZE, (self.w,self.h,self.d))]
        rear, canal = -d/2, d/2
        mouth = canal-2.2
        post = w/2-.32
        grade = .055 if verse(self.request)['slip'] == PROFILES[0] else .095
        # A low shed flattens its roof rather than lowering the cross ties
        # into the hull envelope at the uphill end.
        eave = max(h-w*.19*self.vary('roof-pitch', .07), .18+grade*d+2.3+.40)
        spans = _bond(rear+.23, mouth-.23, ceil((mouth-rear-.46)/(2.3*self.vary('frame-spacing', .09))), False)
        return rear, canal, mouth, post, eave, spans, grade

    def compose(self):
        rear, canal, mouth, post, eave, spans, grade = self.layout()
        half = self.w/2
        dark = self.variant == VARIANTS[1]
        wood = (73,53,43,255) if dark else (143,105,72,255)
        self.PALETTE = dict.fromkeys(KINDS, wood) | dict(
            slip=(166,158,137,255), plinth=(130,74,59,255),
            tile=(113,66,48,255) if dark else (179,92,59,255))

        def surface(z):
            return .18+grade*(canal-z)

        # Stone setts share a planar grade and break joint between rows.
        for row, (a,b) in enumerate(_bond(rear, canal, ceil(self.d/.48), False)):
            for u,v in _bond(-half, half, ceil(self.w/.55), row % 2):
                self.mesh('slip', hull([(x, y, z) for x in (u,v) for z in (a,b)
                                        for y in (0.,surface(z))]))

        frames = [spans[0][0], *(b for _,b in spans)]
        for z in frames:
            for x in (-post,post):
                self.member('post',x-.10,x+.10,surface(z)+.23,eave-.07,z-.10,z+.10)
            self.member('tie',-post-.10,post+.10,eave-.35,eave-.17,z-.11,z+.11)
            for sign in (-1,1):
                self.mesh('brace', hull([(x,y+dy,z+dz)
                          for x,y in ((sign*post,eave-.98),(sign*(post-.68),eave-.33))
                          for dy in (-.07,.07) for dz in (-.07,.07)]))
        for a,b in spans:
            for sign in (-1,1):
                x = sign*post
                self.member('plate',x-.10,x+.10,eave-.20,eave-.06,a-.10,b+.10)
                for u,v in _bond(a-.10,b+.10,ceil((b-a+.20)/.35),False):
                    # Plinth steps with the slip; the upper boards stay vertical.
                    self.member('plinth',x-.15,x+.15,surface(v)-.04,surface(u)+.37,u,v)
                for u,v in _bond(a,b,ceil((b-a)/.23),False):
                    self.member('siding',x+sign*.10,x+sign*.145,surface(u)+.34,eave-.13,u,v-.008)

        # Closed uphill end; the canal gable stays open below the tie.
        for a,b in _bond(-post,post,ceil(2*post/.23),False):
            peak = self.h-(self.h-eave)*max(abs(a),abs(b))/half
            self.member('siding',a,b-.008,surface(rear),peak-.13,rear+.07,rear+.12)
        for sign in (-1,1):
            self.roof_plane('tile',[(sign*half,eave,rear),(sign*half,eave,mouth),
                                    (0,self.h,mouth),(0,self.h,rear)], course=.35,
                            piece=.29, rafter='rafter', spacing=.58, section=(.085,.15))
        return self.document(dict(frames=len(frames), slip_grade=grade, apron=canal-mouth,
                                  launch_width=2*(post-.16)))


def build_document(request):
    return Squero(request).compose()


def random_controls(product, rng):
    return roll(FORMS[product], rng)


def rule_checks(document, form):
    rear, canal, _, _, _, _, grade = Squero(document.request).layout()
    blocked = []
    for p in document.placements:
        if p.role == 'slip':
            continue
        x,y,z = p.position
        w,h,d = p.dimensions
        a,b = max(rear+.25,z-d/2), min(canal,z+d/2)
        if (a < b and abs(x)-w/2 < 1.35 and
                y-h/2 < .18+grade*(canal-a)+2.3 and y+h/2 > .18+grade*(canal-b)):
            blocked.append(p.id)
    yield ('open_launch_path', not blocked, 'The slip has a clear hull passage to the canal.',
           'A member obstructs the launching path.', blocked)
