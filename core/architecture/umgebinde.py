"""Upper Lusatian log room inside a separately bearing timber frame."""
from math import ceil
import sys

from .historic import Composer, _bond, number, oriented_profile
from .schema import ArchitectInfo
from .sonnet import form, roll, verse

ARCHITECT = ArchitectInfo('umgebinde', '1.0.0', 'Upper Lusatian Umgebinde Architect')
PRODUCT = STYLE = 'lusatian-umgebinde-house'
SIZE = dict(width=(5.6, 8), height=(6.3, 8.8), depth=(7.5, 15))
VARIANTS = ('oak-and-red-tile', 'blackwood-and-slate')
PROFILES = ('mirrored-braces', 'parallel-braces')
KINDS = dict(plinth='foundation', log='wall', lintel='beam', foot='foundation',
             post='post', brace='beam', plate='beam', joist='beam', rafter='beam', stud='post',
             plaster='wall', gable='wall', tile='roof', ridge='roof')
SUBSTANCES = dict(plinth='granite', foot='granite', plaster='lime-plaster')
DEFAULT_SUBSTANCE = 'softwood'
FORMS = {PRODUCT: form(PRODUCT, 'Upper Lusatian log room beneath an independently supported half-timbered storey.',
                       (6.4, 7.4, 10), VARIANTS, KINDS, size=SIZE, lines={'bracing': PROFILES})}
DOOR, HEAD, FLOOR, PLATE = .98, 2.27, .24, 2.68


class Umgebinde(Composer):
    module = sys.modules[__name__]
    SIZE = (5.6, 15)

    def layout(self):
        w, h, d = (number(v, k, *SIZE[k]) for k, v in zip(SIZE, (self.w, self.h, self.d)))
        x, z = w/2-.38, d/2-.35
        count = ceil(2*z/(2.38*self.vary('bay-pitch', .055)))
        stations = [-z+2*z*i/count for i in range(count+1)]
        eave = max(4.65, h-1.0*x)
        return x, z, stations, eave

    def substance(self, role, kind):
        if role in ('tile', 'ridge'):
            return 'clay-roof-tile' if self.variant == VARIANTS[0] else 'slate'
        return super().substance(role, kind)

    def compose(self):
        x, z, stations, eave = self.layout()
        dark = self.variant == VARIANTS[1]
        wood = (59, 53, 49, 255) if dark else (115, 72, 40, 255)
        self.PALETTE = dict.fromkeys(KINDS, wood)
        self.PALETTE.update(plinth=(129,126,116,255), foot=(112,111,105,255),
                            plaster=(233,229,214,255) if dark else (246,227,189,255),
                            tile=(70,77,83,255) if dark else (159,73,48,255))
        self.PALETTE['ridge'] = roof_color = self.PALETTE['tile']
        # Inset box stops below the carrying plates and inside every post line.
        ix, iz = x-.29, z-.19
        self.slab('plinth', -ix, ix, -iz, iz, 0, FLOOR, module=.72)
        rows = _bond(FLOOR, HEAD, 10, False) + [(HEAD, HEAD+.15), (HEAD+.15, PLATE-.12)]
        for j,(lo,hi) in enumerate(rows):
            tone = self.pick(f'log-{j}', (0,8,12,17,22))
            self.PALETTE['log'] = tuple(c+tone for c in wood[:3])+(255,)
            for s in (-1,1):
                a,b = sorted((s*ix,s*(ix-.21)))
                self.member('log',a,b,lo,hi,-iz+.21,iz-.21,face='side')
            self.member('log',-ix,ix,lo,hi,iz-.21,iz,face='rear')
            spans = [(-ix,-DOOR/2),(DOOR/2,ix)] if lo < HEAD else [(-ix,ix)]
            for a,b in spans:
                self.member('lintel' if lo == HEAD else 'log',a,b,lo,hi,-iz,-iz+.21,face='front')

        def diagonal(role, pts, at, axis, thickness, **tags):
            self.mesh(role, oriented_profile(pts, thickness, axis, 0, at), **tags)

        def brace(a,b,lo,hi,at,axis,**tags):
            diagonal('brace',[(a-.065,lo),(a+.065,lo),(b+.065,hi),(b-.065,hi)],
                     at,axis,.13,**tags)

        parallel = verse(self.request)['bracing'] == PROFILES[1]
        top = eave-.26
        for s in (-1,1):
            at = s*x
            self.member('plate',at-.11,at+.11,PLATE,PLATE+.19,-z-.10,z+.10,side=s)
            self.member('plate',at-.11,at+.11,top,top+.14,-z-.10,z+.10,side=s)
            for i,t in enumerate(stations):
                self.member('foot',at-.14,at+.14,0,FLOOR,t-.14,t+.14,side=s,station=i)
                self.member('post',at-.105,at+.105,FLOOR,PLATE,t-.10,t+.10,side=s,station=i)
                self.member('stud',at-.095,at+.095,PLATE+.19,top,t-.10,t+.10,side=s)
            for i,(a,b) in enumerate(zip(stations, stations[1:])):
                for j,(lo,hi) in enumerate(_bond(PLATE+.19,top,ceil((top-PLATE-.19)/.28),False)):
                    for l,r in _bond(a+.10,b-.10,ceil((b-a-.20)/.51),j%2):
                        self.member('plaster',at-.045,at+.045,lo,hi,l,r,course=j)
                brace(a+.10,a+.57,PLATE-.60,PLATE,at,'z',level='ground',side=s,bay=i)
                brace(b-.10,b-.57,PLATE-.60,PLATE,at,'z',level='ground',side=s,bay=i)
                u,v = a+.165,b-.165
                if not parallel and i%2:
                    u,v = v,u
                brace(u,v,PLATE+.19,top,at,'z',level='upper',side=s,bay=i)
        for i,t in enumerate(stations):
            self.member('joist',-x-.11,x+.11,PLATE+.19,PLATE+.36,t-.075,t+.075,station=i)
        for t in (-z,z):
            self.member('plate',-x,x,PLATE,PLATE+.19,t-.10,t+.10)
            self.member('plate',-x,x,top,top+.14,t-.10,t+.10)
            n = ceil(2*x/1.05)
            for i,(a,b) in enumerate(_bond(-x,x,n,False)):
                for j,(lo,hi) in enumerate(_bond(PLATE+.19,top,ceil((top-PLATE-.19)/.28),False)):
                    for l,r in _bond(a+.07,b-.07,2,j%2):
                        self.member('plaster',l,r,lo,hi,t-.046,t+.046,course=j)
                self.member('stud',a-.07,a+.07,PLATE+.19,top,t-.095,t+.095)
            self.member('stud',x-.07,x+.07,PLATE+.19,top,t-.095,t+.095)

        edge = self.w/2
        def roof(u):
            return self.h-.065-(self.h-.065-eave)*abs(u)/x

        for s in (-1,1):
            a,b = sorted((0,s*x))
            for t in (-z,z):
                for l,r in _bond(a,b,ceil(x/.21),False):
                    diagonal('gable',[(l,top+.14),(r,top+.14),(r,roof(r)-.08),(l,roof(l)-.08)],t,'x',.14)
            self.roof_plane('tile', [(s*edge,roof(edge),-self.d/2),(s*edge,roof(edge),self.d/2),
                                     (0,roof(0),self.d/2),(0,roof(0),-self.d/2)],
                            thickness=.042, course=.26, piece=.31, rafter='rafter',
                            spacing=.66, section=(.075,.14), side=s)
        for a,b in _bond(-self.d/2,self.d/2,ceil(self.d/.48),False):
            diagonal('ridge',[(-.13,roof(.13)-.022),(.13,roof(.13)-.022),(0,self.h)],(a+b)/2,'x',b-a)
        return self.document(dict(frame_bays=len(stations)-1, door_width=DOOR, log_to_plate_gap=.12))


def build_document(request):
    return Umgebinde(request).compose()


def random_controls(product, rng):
    return roll(FORMS[product],rng)


def rule_checks(document, form):
    x, _, stations, _ = Umgebinde(document.request).layout()
    posts = [p for p in document.placements if p.role == 'post']
    expected = {(s,i) for s in (-1,1) for i in range(len(stations))}
    actual = {(p.parameters['side'],p.parameters['station']) for p in posts
              if abs(p.position[0]-p.parameters['side']*x) < 1e-7
              and abs(p.position[2]-stations[p.parameters['station']]) < 1e-7
              and abs(p.position[1]+p.dimensions[1]/2-PLATE) < 1e-7}
    yield ('lusatian_outer_frame', len(posts) == len(expected) and actual == expected,
           'Separate posts carry the plates at every bay line.', 'Missing or displaced bearing post.', [])
    logs = [p for p in document.placements if p.role == 'log']
    bad = [p.id for p in logs if p.position[1]+p.dimensions[1]/2 > PLATE-.12+1e-7
           or (p.parameters['face'] == 'front' and p.position[1]-p.dimensions[1]/2 < HEAD-1e-7
               and abs(p.position[0])-p.dimensions[0]/2 < DOOR/2-1e-7)]
    yield ('lusatian_inset_log_room',bool(logs) and not bad,
           'The log room clears the plates and the entry.', 'Log room or entry clearance failed.', bad)
