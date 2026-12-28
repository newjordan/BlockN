"""Tinian dovecote: a plain service store below a pierced, patterned loft."""
import math
import sys
from collections import Counter

from .historic import Composer, _bond, number, oriented_profile
from .schema import ArchitectInfo
from .sonnet import form, roll

ARCHITECT = ArchitectInfo('tinos', '1.0.0', 'Tinian Dovecote Architect')
PRODUCT = STYLE = 'tinian-slate-dovecote'
SIZE = {'width': (3.6, 8), 'height': (4.8, 8), 'depth': (3.6, 8)}
VARIANTS = ('whitewash-and-slate', 'rubble-and-slate')
KINDS = dict(wall='wall', lintel='beam', perch='beam', diamond='wall', joist='beam',
             boarding='floor', roof='roof', coping='wall')
DEFAULT_SUBSTANCE = 'limestone'
SUBSTANCES = dict(perch='slate', diamond='slate', joist='oak', boarding='oak', roof='slate')
FORMS = {PRODUCT: form(PRODUCT, 'Cycladic dovecote with open bird entries, slate diamonds and a stepped parapet.',
                      (4.8, 5.8, 4.2), VARIANTS, KINDS, lines={}, size=SIZE)}
THICK = .32
SLOT = .23
SLOT_HEIGHT = .25


class Dovecote(Composer):
    module = sys.modules[__name__]
    SIZE = (3.6, 8)

    def layout(self):
        for key, value in zip(SIZE, (self.w, self.h, self.d)):
            number(value, key, *SIZE[key])
        # Leave room outside the masonry for perches, but keep them within the envelope.
        x, z = self.w/2-.18, self.d/2-.18
        floor = 2.05 + .22*(self.h-4.8)
        roof = self.h-.54
        rows = max(2, math.floor((roof-floor-.22)/(.77*self.vary('loft-row-spacing', .07))))
        band = (roof-floor-.22)/rows
        faces = [('x', sign*z, x) for sign in (-1, 1)] + [
            ('z', sign*x, z-THICK) for sign in (-1, 1)]
        return x, z, floor, roof, rows, band, faces

    def entries(self, face, floor, rows, band):
        _, _, span = face
        for row in range(rows):
            inset = .45 * self.vary('flight-setback', .09) + .23*(row%2)
            n = 1 + math.floor(2*(span-inset)/(.83*self.vary('flight-spacing', .07)))
            for i in range(n):
                yield row, i, -span+inset+2*(span-inset)*i/(n-1), floor+.22+row*band

    def compose(self):
        x,z,floor,roof,rows,band,faces = self.layout()
        pale = self.variant == VARIANTS[0]
        self.PALETTE = dict(wall=(235,227,205,255) if pale else (166,143,115,255),
                            coping=(247,240,218,255) if pale else (183,159,128,255),
                            diamond=(60,72,79,255) if pale else (93,73,62,255),
                            perch=(101,109,114,255), roof=(102,104,110,255),
                            beam=(126,104,81,255), floor=(155,126,94,255))
        for side, face in enumerate(faces):
            axis, outer, span = face
            sign = math.copysign(1,outer)
            inner = outer-sign*THICK

            def member(role,a,b,lo,hi,c=inner,d=outer,**tags):
                ends = (*sorted((a,b)),lo,hi,*sorted((c,d)))
                if axis == 'z':
                    ends = ends[4:]+ends[2:4]+ends[:2]
                self.member(role,*ends,**tags)

            def masonry(a,b,lo,hi):
                for k,(y0,y1) in enumerate(_bond(lo,hi,math.ceil((hi-lo)/.29),False)):
                    for l,r in _bond(a,b,math.ceil((b-a)/.57),k%2):
                        member('wall',l,r,y0,y1)

            if side == 0:
                masonry(-span,-.48,0,1.76)
                masonry(.48,span,0,1.76)
                member('lintel',-.60,.60,1.76,1.92)
                masonry(-span,-.60,1.76,1.92)
                masonry(.60,span,1.76,1.92)
                masonry(-span,span,1.92,floor+.22)
            else:
                masonry(-span,span,0,floor+.22)
            entries = list(self.entries(face,floor,rows,band))
            for row in range(rows):
                left = -span
                y = floor+.22+row*band
                for _,i,u,_ in (entry for entry in entries if entry[0] == row):
                    a,b = u-SLOT/2,u+SLOT/2
                    masonry(left,a,y,y+SLOT_HEIGHT)
                    member('perch',u-.17,u+.17,y-.055,y,outer,outer+sign*.18,
                           face=side,row=row,bay=i)
                    mid = y+SLOT_HEIGHT+(band-SLOT_HEIGHT)/2
                    radius = min(.15,(band-SLOT_HEIGHT)/2-.025)
                    self.mesh('diamond', oriented_profile([(-.15,mid),(0,mid-radius),(.15,mid),
                                                           (0,mid+radius)], .045,axis,u,outer+sign*.020))
                    left = b
                masonry(left,span,y,y+SLOT_HEIGHT)
                masonry(-span,span,y+SLOT_HEIGHT,y+band)
            # Low parapet with a stepped central crest, independent of loft row count.
            for a,b in _bond(-span,span,math.ceil(2*span/.63),False):
                member('coping',a,b,roof,roof+.19)
            for half,low,high in ((.66,.19,.33),(.46,.33,.44),(.24,.44,.54)):
                for a,b in _bond(-half,half,math.ceil(2*half/.69),False):
                    member('coping',a,b,roof+low,roof+high)

        for a,b in _bond(-z+THICK,z-THICK,math.ceil(2*z/.42),False):
            for level in (floor,roof):
                self.member('joist',-x+THICK,x-THICK,level-.21,level-(.065 if level == floor else .095),a,min(b,a+.11))
        for a,b in _bond(-x+THICK,x-THICK,math.ceil(2*x/.29),False):
            self.member('boarding',a,b,floor-.065,floor,-z+THICK,z-THICK)
            self.member('boarding',a,b,roof-.095,roof-.030,-z+THICK,z-THICK)
            for l,r in _bond(-z+THICK,z-THICK,math.ceil(2*z/.60),False):
                self.member('roof',a,b,roof-.030,roof,l,r)
        return self.document({'loft_rows':rows, 'bird_entries':sum(p.role == 'perch' for p in self.placements)})


def substances_for(form):
    return {DEFAULT_SUBSTANCE, *SUBSTANCES.values()}


def build_document(request):
    return Dovecote(request).compose()


def random_controls(product, rng):
    return roll(FORMS[product], rng)


def rule_checks(document, form):
    architect = Dovecote(document.request)
    _,_,floor,_,rows,band,faces = architect.layout()
    expected = {}
    probes = [((0,.91,faces[0][1]+THICK/2),(.43,.82,THICK/2))]
    for side,face in enumerate(faces):
        axis,outer,_ = face
        sign = math.copysign(1,outer)
        for row,i,u,y in architect.entries(face,floor,rows,band):
            def point(h,c):
                return (u,h,c) if axis == 'x' else (c,h,u)
            expected[side,row,i] = point(y-.0275,outer+sign*.09)
            half = (.10,.10,THICK/2) if axis == 'x' else (THICK/2,.10,.10)
            probes.append((point(y+SLOT_HEIGHT/2,outer-sign*THICK/2),half))
    perches = [p for p in document.placements if p.role == 'perch']
    matched = Counter()
    for p in perches:
        key = tuple(p.parameters.get(k) for k in ('face','row','bay'))
        if key in expected and math.dist(p.position,expected[key]) < 1e-6:
            matched[key] += 1
    yield ('landing_perches', matched == Counter(expected.keys()) and len(perches) == len(expected),
           'Every bird entry has a landing perch.', 'A perch is missing, duplicated, or displaced.',
           [p.id for p in perches])
    blocked = [p.id for p in document.placements if any(
        all(abs(v-c) < h+w/2-1e-6 for v,c,h,w in zip(p.position,center,half,p.dimensions))
        for center,half in probes)]
    yield ('open_entries', not blocked, 'The service door and bird slots pass through the walls.',
           'A service or bird entry is obstructed.', blocked)
