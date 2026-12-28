"""Chicago School office block: shop base, repetitive office shaft, emphatic crown."""
from math import ceil
import sys

from .masonry import MAX_COURSE, MAX_STRETCHER
from .schema import ArchitectInfo
from .sonnet import Poem, controls_for, form

ARCHITECT = ArchitectInfo('chicagoschool', '1.0.0', 'Chicago School Office Block Architect')
PRODUCT = STYLE = 'chicago-school-office-block'
VARIANTS = ('buff-terracotta', 'umber-and-cream')
CROWNS = ('dentilled-cornice', 'paneled-parapet')
DOOR = (1.24, 2.32)
KINDS = dict(plinth='foundation', pier='column', spandrel='wall', fixed_light='window',
             sash='window', mullion='beam', display='window', lintel='beam',
             sill='beam', floor='slab', crown='roof', crown_detail='ornament')
DEFAULT_SUBSTANCE = 'fired-clay-brick'
SUBSTANCES = dict(plinth='limestone', fixed_light='window-glass', sash='window-glass',
                  display='window-glass', mullion='wrought-iron', floor='cast-concrete',
                  sill='limestone', crown='terracotta', crown_detail='terracotta')
FORMS = {PRODUCT: form(PRODUCT, 'Tripartite commercial block with recessed Chicago windows.',
                       (14., 23., 17.), VARIANTS, KINDS, lines={'crown': CROWNS},
                       size=dict(width=(10., 26.), height=(15., 36.), depth=(10., 28.)))}
random_controls = controls_for(sys.modules[__name__])


def rhythm(w, d):
    # Odd street grid keeps the common entrance centered as the frontage grows.
    return 2*ceil(max(0., w-11.)/7.8)+3, ceil(d/3.35)


class Office(Poem):
    module = sys.modules[__name__]
    SIZE = (10., 36.)

    def compose(self):
        buff = self.variant == VARIANTS[0]
        self.PALETTE = dict.fromkeys(KINDS, (180, 141, 99, 255) if buff else (116, 78, 65, 255))
        self.PALETTE.update(dict.fromkeys(('fixed_light', 'sash', 'display'), (72, 109, 122, 220)))
        self.PALETTE.update(dict.fromkeys(('plinth', 'lintel', 'crown', 'crown_detail', 'sill'),
                                            (211, 181, 139, 255) if buff else (226, 212, 181, 255)))
        self.PALETTE.update(mullion=(49, 53, 51, 255), floor=(151, 143, 129, 255))
        a, b = self.w/2, self.d/2
        dentils = self.line('crown') == CROWNS[0]
        inset = .36 if dentils else .14
        x0, z0 = a-inset, b-inset
        nx, nz = rhythm(self.w, self.d)
        base = 3.65*self.vary('shop-height', .045)
        crown = self.h-.86
        offices = max(3, round((crown-base)/3.1))
        pitch = (crown-base)/offices

        def face(along_x, sign, plane, run, count, street=False):
            def part(role, l, r, low, high, near=0., far=.27, **tags):
                n0, n1 = sorted((sign*(plane-far), sign*(plane-near)))
                masonry = role in {'plinth', 'pier', 'spandrel', 'crown'}
                columns = ceil((r-l)/MAX_STRETCHER) if masonry else 1
                courses = ceil((high-low)/MAX_COURSE) if masonry else 1
                for row in range(courses):
                    y0 = low+(high-low)*row/courses
                    y1 = low+(high-low)*(row+1)/courses
                    for col in range(columns):
                        u = l+(r-l)*col/columns
                        v = l+(r-l)*(col+1)/columns
                        coords = (u,v,y0,y1,n0,n1) if along_x else (n0,n1,y0,y1,u,v)
                        self.member(role, *coords, **tags)

            for i in range(count):
                l, r = -run+2*run*i/count, -run+2*run*(i+1)/count
                mid = (l+r)/2
                part('plinth', l,r,0.,.16)
                for j in range(offices+1):
                    low = .16 if j == 0 else base+(j-1)*pitch
                    high = base if j == 0 else base+j*pitch
                    entry = street and i == count//2 and j == 0
                    half = DOOR[0]/2 if entry else (r-l)*(.39 if j == 0 else .36)
                    u, v = mid-half, mid+half
                    bottom = low if entry else low+(.42 if not j else .69)
                    top = low+DOOR[1] if entry else high-(.51 if not j else .42)
                    part('pier', l,u,low,high)
                    part('pier', v,r,low,high)
                    part('lintel' if not j else 'spandrel', u,v,top,high,
                         opening='entry' if entry else None)
                    if entry:
                        continue
                    part('spandrel', u,v,low,bottom)
                    part('sill', u,v,bottom-.115,bottom,-.07,.18)
                    if j == 0:
                        for left, right in ((u, mid), (mid, v)):
                            part('display', left,right,bottom,top-.39,.16,.19)
                            part('display', left,right,top-.39,top,.16,.19)
                        part('mullion', u,v,top-.42,top-.37,.105,.19)
                        part('mullion', mid-.023,mid+.023,bottom,top,.105,.19)
                    else:
                        q, s = mid-half*.51, mid+half*.51
                        part('fixed_light', q,s,bottom,top,.16,.19)
                        for k, m in ((u,q),(s,v)):
                            part('sash', k,m,bottom,top,.16,.19)
                            part('mullion', k,m,(bottom+top)/2-.022,(bottom+top)/2+.022,.10,.19)
                        for x in (q,s):
                            part('mullion', x-.023,x+.023,bottom,top,.10,.19)
                part('crown', l-inset if along_x and i == 0 else l,
                     r+inset if along_x and i == count-1 else r, crown,self.h,-inset,.27)
                if dentils:
                    for k in range(1, 8):
                        x = l+(r-l)*k/8
                        part('crown_detail', x-.064,x+.064,crown-.18,crown+.12,-inset,-.014)
                else:
                    half = min((r-l)/2-.16, 1.48)
                    part('crown_detail', mid-half,mid+half,crown+.20,self.h-.18,-inset,.02)

        for sign in (-1, 1):
            face(True, sign, z0, x0, nx, street=sign < 0)
            face(False, sign, x0, z0-.27, nz)
        # Open interior above each slab; the final slab is the flat roof behind the crown.
        for j in range(offices+1):
            y = base+j*pitch
            self.member('floor', -x0+.27,x0-.27,y-.17,y,-z0+.27,z0-.27)
        return self.document(dict(street_bays=nx, side_bays=nz, office_storeys=offices,
                                  crown=self.line('crown')))


def build_document(request):
    return Office(request).compose()


def rule_checks(document, _form):
    office = Office(document.request)
    parts = document.placements
    entries = [p for p in parts if p.parameters.get('opening') == 'entry']
    entry_ok = len(entries) == 1 and abs(entries[0].dimensions[0]-DOOR[0]) < 1e-6 and abs(
        entries[0].position[1]-entries[0].dimensions[1]/2-.16-DOOR[1]) < 1e-6
    yield ('shop_entry', entry_ok, 'Centered entrance has a fixed opening.',
           'Missing or stretched entrance.', [p.id for p in entries] if not entry_ok else [])
    fixed = [p for p in parts if p.role == 'fixed_light']
    nx, nz = rhythm(office.w, office.d)
    levels = sum(p.role == 'floor' for p in parts)-1
    ok = levels >= 3 and len(fixed) == (2*nx+2*nz)*levels and sum(
        p.role == 'sash' for p in parts) == 2*len(fixed)
    yield ('chicago_windows', ok, 'Office bays pair one fixed light with two sash lights.',
           'Incorrect tripartite glazing.', [])
    expected = (2*nx+2*nz)*(7 if office.line('crown') == CROWNS[0] else 1)
    yield ('crown_rhythm', sum(p.role == 'crown_detail' for p in parts) == expected,
           'Crown repeats evenly with the bay grid.', 'Incomplete crown rhythm.', [])
