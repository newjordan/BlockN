"""Engadine farmhouse with deep splayed lights and incised lime-plaster motifs."""
from math import ceil
import sys

from .historic import Composer, _bond, number, oriented_profile
from .schema import ArchitectInfo
from .sonnet import form, roll, verse

ARCHITECT = ArchitectInfo('engadine', '1.0.0', 'Engadine Farmhouse Architect')
PRODUCT = STYLE = 'engadine-sgraffito-farmhouse'
SIZE = dict(width=(6.4, 11.), height=(6.2, 8.), depth=(7., 14.))
PROFILES = ('diamond-band', 'rosette-band')
VARIANTS = ('chalk-and-graphite', 'cream-and-umber')
KINDS = dict(floor='floor', wall='wall', reveal='wall', glass='window',
             frame='beam', door='door', gable='wall', motif='ornament',
             rafter='beam', slate='roof', ridge='roof')
DEFAULT_SUBSTANCE = 'lime-plaster'
SUBSTANCES = dict(wall='granite', gable='granite', floor='granite', slate='slate', ridge='slate', glass='window-glass',
                  frame='softwood', door='softwood', rafter='softwood')
FORMS = {PRODUCT: form(PRODUCT, 'An Engadine farmhouse with deep-set windows and geometric sgraffito.',
                       (8.4, 6.9, 10.), VARIANTS, KINDS, size=SIZE,
                       lines={'ornament': PROFILES})}


class Engadine(Composer):
    module = sys.modules[__name__]
    SIZE = (6.2, 14.)

    def compose(self):
        w, h, d = (number(v, k, *SIZE[k]) for k, v in zip(SIZE, (self.w, self.h, self.d)))
        pattern = verse(self.request)['ornament']
        cool = self.variant == VARIANTS[0]
        plaster = (235, 231, 219, 255) if cool else (234, 211, 175, 255)
        slate = (71, 80, 93) if cool else (103, 82, 67)
        timber = (96, 68, 46, 255)
        self.PALETTE = dict.fromkeys(('wall', 'gable', 'reveal'), plaster)
        self.PALETTE.update(floor=(123, 118, 105, 255), frame=timber, door=timber,
                            rafter=timber, glass=(62, 82, 88, 255), ridge=(*slate, 255),
                            motif=(85, 82, 76, 255) if cool else (124, 70, 46, 255))
        x, z, t = w/2-.29, d/2-.32, .55
        base, plate = .13, 4.87
        peak = h-.08
        pitch = (peak-plate-.14)/x
        bays = max(3, round(2*x/self.pick('bay-spacing', (2.15, 2.45, 2.65))))
        centers = [-x+2*x*(i+.5)/bays for i in range(bays)]
        entry = bays//2

        def prism(role, points, a, b, **tags):
            self.mesh(role, oriented_profile(points, b-a, 'x', 0, (a+b)/2), **tags)

        def masonry(l,r,low,high,a,b):
            along_x = r-l >= b-a
            u,v = (l,r) if along_x else (a,b)
            for course,(y0,y1) in enumerate(_bond(low,high,ceil((high-low)/.36),False)):
                for u0,u1 in _bond(u,v,ceil((v-u)/.75),bool(course%2)):
                    bounds = (u0,u1,y0,y1,a,b) if along_x else (l,r,y0,y1,u0,u1)
                    self.member('wall',*bounds,course=course)

        self.slab('floor', -x,x,-z,z,0,base,module=.62)
        for side in (-1,1):
            l,r = sorted((side*x,side*(x-t)))
            masonry(l,r,base,plate,-z+t,z-t)
        masonry(-x,x,base,plate,-z,-z+t)
        cursor = -x
        for i,c in enumerate(centers):
            masonry(cursor,c-.69,base,plate,z-t,z)
            cursor = c+.69
            openings = [(base,2.32,True) if i == entry else (1.04,2.14,False),
                        (3.03,4.13,False)]
            bottom = base
            for low,high,door in openings:
                if low > bottom:
                    masonry(c-.69,c+.69,bottom,low,z-t,z)
                bottom = high
                inner = .61 if door else .37
                for side in (-1,1):
                    outer_x, inner_x = c+side*.69,c+side*inner
                    # Extrude the splay in plan, then map the extrusion to vertical.
                    mesh = oriented_profile([(outer_x,0),(inner_x,-t),(outer_x,-t)],
                                            high-low,'x',0,(low+high)/2)
                    mesh.vertices = mesh.vertices[:, [0,2,1]] + (0,0,z)
                    mesh.invert()
                    self.mesh('reveal',mesh,bay=i,side=side,level=low)
                if door:
                    for u,v in _bond(c-inner,c+inner,9,False):
                        self.member('door',u,v-.003,low,high,z-t-.04,z-t,bay=i)
                else:
                    self.member('glass',c-inner,c+inner,low,high,z-t-.046,z-t-.022,bay=i,level=low)
                    for u in (c-inner+.025,c,c+inner-.025):
                        self.member('frame',u-.025,u+.025,low,high,z-t-.022,z-t+.02)
                    for y in (low+.025,(low+high)/2,high-.025):
                        self.member('frame',c-inner,c+inner,y-.025,y+.025,z-t-.022,z-t+.02)
            masonry(c-.69,c+.69,bottom,plate,z-t,z)
            for j in range(-2,3):
                u,y = c+j*.24, 4.51
                if pattern == PROFILES[0]:
                    shapes = [[(u-.087,y),(u,y-.117),(u+.087,y),(u,y+.117)]]
                else:
                    shapes = [[(a-.034,b),(a,b-.048),(a+.034,b),(a,b+.048)]
                              for a,b in ((u-.055,y),(u+.055,y),(u,y-.071),(u,y+.071))]
                for shape in shapes:
                    prism('motif',shape,z,z+.007,bay=i,pattern=pattern)
        masonry(cursor,x,base,plate,z-t,z)
        for end in (-1,1):
            a,b = sorted((end*z,end*(z-t)))
            crown = peak-.14
            for course,(low,high) in enumerate(_bond(plate,crown,ceil((crown-plate)/.29),False)):
                span = (crown-low)/pitch
                shoulder = max(0.,(crown-high)/pitch)
                if shoulder < 1e-8:
                    shoulder = 0.
                for l,r in _bond(-span,span,ceil(2*span/.72),bool(course%2)):
                    top = [(u,min(high,crown-pitch*abs(u))) for u in
                           sorted({l,r,*(v for v in (-shoulder,shoulder) if l+1e-8<v<r-1e-8)},reverse=True)]
                    points = [(l,low),(r,low),*((u,y) for u,y in top if y>low+1e-8)]
                    prism('gable',points,a,b,end=end,course=course,unit='profile_course')

        def slope_member(role,l,r,a,b,offset,thickness,**tags):
            yl,yr = (peak-pitch*abs(u)-offset for u in (l,r))
            prism(role,[(l,yl-thickness),(r,yr-thickness),(r,yr),(l,yl)],a,b,**tags)

        n = ceil(2*z/.82)
        for i in range(n+1):
            a = -z+2*z*i/n
            for l,r in ((-w/2,0),(0,w/2)):
                slope_member('rafter',l,r,a-.04,a+.04,.085,.15)
        rows = ceil(w/2/.35)
        for side in (-1,1):
            for row in range(rows):
                l,r = sorted((side*w/2*(1-row/rows),side*w/2*max(0,1-(row+1.13)/rows)))
                for a,b in _bond(-d/2,d/2,ceil(d/.59),bool(row%2)):
                    shade = self.pick(f'slate-{self.counts["slate"]}', (-9,-4,0,5,9))
                    self.PALETTE['slate'] = tuple(v+shade for v in slate)+(255,)
                    slope_member('slate',l,r,a,b,.018*(rows-row)/rows,.055,course=row,side=side)
        for a,b in _bond(-d/2,d/2,ceil(d/.62),False):
            prism('ridge',[(-.14,peak-.13),(.14,peak-.13),(.14,peak-.06),(0,h),(-.14,peak-.06)],a,b)
        return self.document(dict(ornament=pattern, facade_bays=bays))


def build_document(request):
    return Engadine(request).compose()


def random_controls(product, rng):
    return roll(FORMS[product], rng)


def rule_checks(document, form):
    panes = [p for p in document.placements if p.role == 'glass']
    splays = {(p.parameters['bay'], p.parameters['level'], p.parameters['side']): p
              for p in document.placements if p.role == 'reveal'}
    bad = [p.id for p in panes if any(
        (s := splays.get((p.parameters['bay'], p.parameters['level'], side))) is None
        or s.dimensions[0] < .30 or s.dimensions[2] < .54 for side in (-1,1))]
    yield ('engadine_splayed_lights', bool(panes) and not bad,
           'Each recessed light has two deep splayed jambs.',
           'A recessed light or its jambs are missing.', bad)
