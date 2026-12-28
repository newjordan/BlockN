"""Southern Moroccan earthen courtyard house with four battered corner towers."""
from math import ceil
import sys

from .historic import Composer, _bond, hull, number, oriented_profile
from .schema import ArchitectInfo
from .sonnet import form, roll, verse

ARCHITECT = ArchitectInfo('tighremt', '1.0.0', 'Atlas Tighremt Architect')
PRODUCT = STYLE = 'atlas-tighremt-courtyard-house'
SIZE = dict(width=(10., 20.), height=(7.5, 13.), depth=(10., 22.))
VARIANTS = ('red-earth', 'golden-earth')
CROWNS = ('stepped-crown', 'plain-crown')
KINDS = dict(socle='wall', lift='wall', wing='wall', joist='beam', deck='roof',
             parapet='wall', lintel='beam', crown='wall', plaque='wall')
DEFAULT_SUBSTANCE = 'mud-brick'
SUBSTANCES = dict(socle='sandstone', joist='softwood', lintel='softwood', deck='earth-fill')
FORMS = {PRODUCT: form(PRODUCT, 'Four battered earthen towers around an open central court.',
                       (13., 9., 15.), VARIANTS, KINDS, size=SIZE, lines={'crown': CROWNS})}
ENTRY_WIDTH, ENTRY_HEIGHT = 1.34, 2.18


class Tighremt(Composer):
    module = sys.modules[__name__]
    SIZE = (7.5, 22.)

    def layout(self):
        w, h, d = (number(v, key, *SIZE[key]) for key, v in zip(SIZE, (self.w, self.h, self.d)))
        reach = 1.20*self.vary('wing-depth', .12)
        return w/2, h, d/2, reach, self.vary('tower-batter', .18)*.30

    def compose(self):
        x, h, z, r, batter = self.layout()
        stepped = verse(self.request)['crown'] == CROWNS[0]
        earth = (166, 99, 70) if self.variant == VARIANTS[0] else (189, 140, 89)
        self.PALETTE = dict.fromkeys(KINDS, (*earth, 255))
        self.PALETTE.update(socle=(113, 98, 82, 255), joist=(85, 61, 43, 255),
                            lintel=(85, 61, 43, 255), deck=(139, 109, 79, 255),
                            plaque=tuple(c+21 for c in earth)+(255,))
        roof_y = h-1.85
        crown_y = h-(.48 if stepped else .30)
        for sx in (-1, 1):
            for sz in (-1, 1):
                cx, cz = sx*(x-r), sz*(z-r)
                tower = f'{sx}:{sz}'
                face_roles = ('front', 'rear', 'left', 'right')
                # Each ring is made of four wall lifts, not a solid tower core.
                def wall(role, face, lo, hi, start, end, **tags):
                    verts = []
                    for y in (lo, hi):
                        a = r-batter*y/h
                        for u in (start*a, end*a):
                            for v in (a-.29, a):
                                xx, zz = {'front': (u,-v), 'rear': (u,v),
                                          'left': (-v,u), 'right': (v,u)}[face]
                                verts.append((cx+xx,y,cz+zz))
                    self.mesh(role, hull(verts), tower=tower, face=face, **tags)

                for face in face_roles:
                    wall('socle', face, 0, .38, -1, 1)
                    windows = (roof_y+.18, roof_y+.76)
                    cuts = [.38, *windows, crown_y]
                    outward = 'front' if sz < 0 else 'rear'
                    course = 0
                    for a,b in zip(cuts, cuts[1:]):
                        for lo,hi in _bond(a,b,ceil((b-a)/.63),False):
                            shade = self.pick(f'{tower}-{course}', (-4, 0, 2, 4))
                            self.PALETTE['lift'] = tuple(c+shade for c in earth)+(255,)
                            spans = ((-1,-.10),(.10,1)) if face == outward and a == windows[0] else ((-1,1),)
                            for start,end in spans:
                                wall('lift',face,lo,hi,start,end,course=course)
                            course += 1
                    # Full-width parapet base, with a shorter raised cap in the stepped profile.
                    if stepped:
                        wall('crown',face,crown_y,h-.24,-1,1)
                        wall('crown',face,h-.24,h,-.56,.56)
                    else:
                        wall('crown',face,crown_y,h,-1,1)
                for off in (-.56,.56):
                    y = roof_y+1.04
                    face_z = cz + sz*(r-batter*y/h)
                    self.mesh('plaque', oriented_profile([(cx+off-.16,y), (cx+off,y-.16),
                              (cx+off+.16,y), (cx+off,y+.16)], .075, 'x', 0, face_z), tower=tower)
                a = r-batter*(crown_y-.12)/h
                self.member('deck',cx-a+.24,cx+a-.24,crown_y-.23,crown_y-.12,
                            cz-a+.24,cz+a-.24,tower=tower)

        # The four roofed galleries surround a clear, open-to-sky courtyard.
        # Front and back wings span tower centers; side wings stop at their inner edges.
        for face, long, offset, axis in (('front', x-r, -(z-r), 'x'), ('rear', x-r,z-r,'x'),
                                         ('left', z-2*r+.40,-(x-r),'z'), ('right',z-2*r+.40,x-r,'z')):
            outer_sign = -1 if face in ('front','left') else 1
            inner = offset-outer_sign*(r-.29)
            outer = offset+outer_sign*(r-.29)
            near,far = sorted((inner,outer))

            def part(role, a, b, lo, hi, p, q, **tags):
                if axis == 'x':
                    self.member(role,a,b,lo,hi,p,q,face=face,**tags)
                else:
                    self.member(role,p,q,lo,hi,a,b,face=face,**tags)

            for line, cross in (('outer',outer),('inner',inner)):
                opening = ENTRY_WIDTH/2 if face == 'front' or line == 'inner' else 0
                header = ENTRY_HEIGHT+.14
                for lo,hi in ((0,.38),(.38,ENTRY_HEIGHT),(ENTRY_HEIGHT,header),(header,roof_y-.20)):
                    gap = opening + (.18 if lo == ENTRY_HEIGHT else 0)
                    runs = ((-long,-gap),(gap,long)) if opening and lo < header else ((-long,long),)
                    for start,end in runs:
                        for a,b in _bond(start,end,ceil((end-start)/1.5),False):
                            for yl,yh in _bond(lo,hi,ceil((hi-lo)/.58),False):
                                part('socle' if lo == 0 else 'wing',a,b,yl,yh,cross-.14,cross+.14,line=line)
                if opening:
                    part('lintel',-opening-.18,opening+.18,ENTRY_HEIGHT,ENTRY_HEIGHT+.14,
                         cross-.155,cross+.155,line=line)
                for a,b in _bond(-long,long,ceil(2*long/1.5),False):
                    part('parapet',a,b,roof_y,roof_y+.37,cross-.14,cross+.14,line=line)
            for a,b in _bond(-long,long,ceil((2*long)/.58),False):
                mid = (a+b)/2
                part('joist',mid-.06,mid+.06,roof_y-.20,roof_y-.08,near-.10,far+.10)
                part('deck',a,b,roof_y-.08,roof_y,near-.14,far+.14)
        return self.document(dict(crown=verse(self.request)['crown'], courtyard_half_span=(x-2*r,z-2*r),
                                  tower_batter=batter, entry_width=ENTRY_WIDTH))


def build_document(request):
    return Tighremt(request).compose()


def random_controls(product, rng):
    return roll(FORMS[product], rng)


def rule_checks(document, form):
    x, _, z, r, _ = Tighremt(document.request).layout()
    towers = {(p.parameters['tower'], p.parameters['face']) for p in document.placements if p.role == 'crown'}
    expected = {(f'{sx}:{sz}', face) for sx in (-1,1) for sz in (-1,1)
                for face in ('front','rear','left','right')}
    yield ('four_crowned_towers', towers == expected, 'All four towers have four crowned faces.',
           'A tower crown is incomplete.', [])
    blocked = [p.id for p in document.placements
               if abs(p.position[0])-p.dimensions[0]/2 < x-2*r-1e-8
               and abs(p.position[2])-p.dimensions[2]/2 < z-2*r-1e-8]
    yield ('open_courtyard', not blocked, 'The central court is open to the sky.',
           'Construction intrudes into the court.', blocked)
    closed = [p.id for p in document.placements if p.parameters.get('face') == 'front'
              and p.position[1]-p.dimensions[1]/2 < ENTRY_HEIGHT-1e-8
              and abs(p.position[0])-p.dimensions[0]/2 < ENTRY_WIDTH/2-1e-8]
    yield ('clear_entry_passage', not closed, 'Both walls leave the entrance passage open.',
           'Construction blocks the entrance passage.', closed)
