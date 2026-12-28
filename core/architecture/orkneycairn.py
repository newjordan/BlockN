"""Maeshowe-type chambered cairn, shown without the covering mound."""
from math import ceil
import sys

from .historic import Composer, _bond, number
from .schema import ArchitectInfo
from .sonnet import form, roll, verse

ARCHITECT = ArchitectInfo('orkneycairn', '1.0.0', 'Orkney Chambered Cairn Architect')
PRODUCT = STYLE = 'orkney-chambered-cairn'
SIZE = dict(width=(6, 9), height=(4.4, 6.2), depth=(9, 15))
VARIANTS = ('grey-flagstone', 'russet-flagstone')
PROFILES = ('paired-cells', 'three-cells')
KINDS = dict(paving='floor', passage='wall', passage_cap='roof', chamber='wall',
             cell_cap='roof', corbel='wall', crown='roof')
DEFAULT_SUBSTANCE = 'sandstone'
FORMS = {PRODUCT: form(PRODUCT, 'Low flagstone passage to a corbelled chamber with recessed cells.',
                       (7.4, 5.1, 11), VARIANTS, KINDS, size=SIZE, lines={'cells': PROFILES})}
CHAMBER_HALF = 1.31
FLOOR, ENTRY, HEAD, SPRING = .12, .85, 1.22, 2.12
CELL_W, CELL_D, CELL_HEAD = .94, 1.05, 1.03


class Cairn(Composer):
    module = sys.modules[__name__]
    SIZE = (4.4, 15)

    def layout(self):
        w, h, d = (number(v, k, *SIZE[k]) for k, v in zip(SIZE, (self.w, self.h, self.d)))
        x, z = w/2, d/2
        rear = z-1.48
        center = rear-1.6*self.vary('chamber-depth', .11)
        front = 2*center-rear
        return x, h, z, front, center, rear

    def compose(self):
        x, h, z, front, center, rear = self.layout()
        profile = verse(self.request)['cells']
        stone = (119, 120, 111) if self.variant == VARIANTS[0] else (148, 111, 88)
        self.PALETTE = dict.fromkeys(KINDS, (*stone, 255))
        a = CHAMBER_HALF
        wall_front = front-.64
        bays = ceil((wall_front+z)/self.pick('passage-module', (.56, .61, .66)))
        self.slab('paving', -x, x, wall_front, z, 0, FLOOR, module=.61)
        self.slab('paving', -.99, .99, -z, wall_front, 0, FLOOR, module=.55)

        def run(role, l, r, f, b, lo, hi, course, along_x=True, **tags):
            left, right = (l,r) if along_x else (f,b)
            for u,v in _bond(left, right, ceil((right-left)/.68), course%2):
                shade = self.pick(f'{role}-{self.counts[role]}', (-15,-9,-4,0,6,12))
                self.PALETTE[role] = (*(c+shade for c in stone),255)
                bounds = (u,v,lo,hi,f,b) if along_x else (l,r,lo,hi,u,v)
                self.member(role,*bounds,course=course,**tags)

        for i,(lo,hi) in enumerate(_bond(FLOOR, HEAD, 5, False)):
            for l,r in ((-.99,-ENTRY/2),(ENTRY/2,.99)):
                run('passage',l,r,-z,wall_front,lo,hi,i,False,face='side')
        for i,(f,b) in enumerate(_bond(-z,wall_front,bays,False)):
            self.member('passage_cap',-.99,.99,HEAD,HEAD+.18,f,b,bay=i)

        # Low doors in the side walls lead to capped recesses in the wall mass.
        rec_lo, rec_hi = center-CELL_W/2, center+CELL_W/2
        bands = [(FLOOR,CELL_HEAD),(CELL_HEAD,CELL_HEAD+.18),
                 (CELL_HEAD+.18,HEAD),(HEAD,HEAD+.18),(HEAD+.18,SPRING)]
        course = 0
        for start,stop in bands:
            for lo,hi in _bond(start,stop,ceil((stop-start)/.21),False):
                for side in (-1,1):
                    for f,b in ((front,rec_lo-.14),(rec_hi+.14,rear)):
                        l,r = sorted((side*a,side*x))
                        run('chamber',l,r,f,b,lo,hi,course)
                    l,r = sorted((side*(a+CELL_D),side*x))
                    run('chamber',l,r,rec_lo-.14,rec_hi+.14,lo,hi,course)
                    l,r = sorted((side*a,side*(a+CELL_D)))
                    for f,b in ((rec_lo-.14,rec_lo),(rec_hi,rec_hi+.14)):
                        if lo != CELL_HEAD:
                            run('chamber',l,r,f,b,lo,hi,course)
                    if lo >= CELL_HEAD:
                        role = 'cell_cap' if lo == CELL_HEAD else 'chamber'
                        run(role,l,r,rec_lo-.14 if role=='cell_cap' else rec_lo,
                            rec_hi+.14 if role=='cell_cap' else rec_hi,lo,hi,course,cell=side)
                cut = (ENTRY/2+.19 if lo == HEAD else ENTRY/2) if lo < HEAD+.18 else 0
                for l,r in ([(-x,-cut),(cut,x)] if cut else [(-x,x)]):
                    run('chamber',l,r,wall_front,front,lo,hi,course)
                if lo == HEAD:
                    self.member('passage_cap',-cut,cut,lo,HEAD+.18,wall_front,front)
                if profile == PROFILES[1] and lo < CELL_HEAD+.18:
                    for l,r in ((-x,-.61),(.61,x)):
                        run('chamber',l,r,rear,z,lo,hi,course)
                    run('chamber',-.61,.61,rear+CELL_D,z,lo,hi,course)
                    if lo < CELL_HEAD:
                        for l,r in ((-.61,-CELL_W/2),(CELL_W/2,.61)):
                            run('chamber',l,r,rear,rear+CELL_D,lo,hi,course)
                    else:
                        self.member('cell_cap',-.61,.61,lo,hi,rear,rear+CELL_D,course=course,cell=0)
                else:
                    run('chamber',-x,x,rear,z,lo,hi,course)
                course += 1

        # Inward advances are smaller than the bearing depth of each ring.
        top = h-.23
        levels = ceil((top-SPRING)/.19)
        radius_z = rear-center
        for i,(lo,hi) in enumerate(_bond(SPRING,top,levels,False),1):
            t = i/levels
            ix, iz = a+(.27-a)*t, radius_z+(.29-radius_z)*t
            band = .64-.19*t
            ox, oz = ix+band, iz+band
            for f,b in ((center-oz,center-iz),(center+iz,center+oz)):
                run('corbel',-ox,ox,f,b,lo,hi,i,face='end')
            for l,r in ((-ox,-ix),(ix,ox)):
                run('corbel',l,r,center-iz,center+iz,lo,hi,i,False,face='side')
        self.member('crown',-.72,.72,top,h,center-.74,center+.74)
        return self.document(dict(cells=profile, passage_bays=bays, corbel_courses=levels))


def build_document(request):
    return Cairn(request).compose()


def random_controls(product, rng):
    return roll(FORMS[product], rng)


def rule_checks(document, form):
    model = Cairn(document.request)
    _, h, z, front, center, rear = model.layout()
    pieces = document.placements

    def intrusions(lo, hi):
        return [p.id for p in pieces if all(c+s/2 > a+1e-6 and c-s/2 < b-1e-6
                                           for c,s,a,b in zip(p.position,p.dimensions,lo,hi))]

    blocked = intrusions((-ENTRY/2,FLOOR,-z),(ENTRY/2,HEAD,front))
    yield ('cairn_clear_passage', not blocked, 'The crawl passage is clear.',
           'Stone intrudes into the crawl passage.', blocked)
    cells = {-1, 1}
    if verse(document.request)['cells'] == PROFILES[1]:
        cells.add(0)
    capped = {p.parameters.get('cell') for p in pieces if p.role == 'cell_cap'}
    for side in (-1,1):
        l,r = sorted((side*CHAMBER_HALF,side*(CHAMBER_HALF+CELL_D)))
        blocked.extend(intrusions((l,FLOOR,center-CELL_W/2),(r,CELL_HEAD,center+CELL_W/2)))
    if 0 in cells:
        blocked.extend(intrusions((-CELL_W/2,FLOOR,rear),(CELL_W/2,CELL_HEAD,rear+CELL_D)))
    yield ('cairn_recesses', capped == cells and not blocked, 'The intended cells open beneath stone caps.',
           'A side cell is blocked, missing, or uncapped.', blocked)
    courses = {}
    for p in pieces:
        if p.role == 'corbel':
            courses.setdefault(p.parameters['course'], []).append(p)
    axes = [(CHAMBER_HALF,rear-center)]
    for _, parts in sorted(courses.items()):
        sides = [abs(p.position[0])-p.dimensions[0]/2 for p in parts if p.parameters.get("face") == "side"]
        ends = [abs(p.position[2]-center)-p.dimensions[2]/2 for p in parts if p.parameters.get("face") == "end"]
        axes.append((min(sides, default=-1), min(ends, default=-1)))
    advance = all(0 < a-b < .23 and 0 < c-d < .23 for (a,c),(b,d) in zip(axes,axes[1:]))
    closed = any(p.role == 'crown' and p.dimensions[0]/2 > axes[-1][0]
                 and p.dimensions[2]/2 > axes[-1][1] for p in pieces)
    yield ('cairn_corbel_closure', set(courses) == set(range(1, ceil((h-.23-SPRING)/.19)+1)) and advance and closed,
           'Corbel courses step inward to a closing stone.', 'The chamber lacks a continuous corbel closure.', [])
