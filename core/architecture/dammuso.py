"""Pantelleria dammuso: thick lava-stone walls and a white rain-catching vault."""
from math import ceil, cos, pi, sin
import sys

from .historic import Composer, _bond, number, oriented_profile
from .schema import ArchitectInfo
from .sonnet import form, roll, verse

ARCHITECT = ArchitectInfo('dammuso', '1.0.0', 'Pantelleria Dammuso Architect')
PRODUCT = STYLE = 'pantelleria-dammuso'
SIZE = dict(width=(4.6, 7.), height=(3.8, 5.6), depth=(5.4, 11.))
PROFILES = ('low-vault', 'high-vault')
VARIANTS = ('black-lava-whitewash', 'russet-lava-ivory')
KINDS = dict(wall='wall', end='wall', floor='floor', vault='roof', wash='roof', gutter='roof')
DEFAULT_SUBSTANCE = 'basalt'
SUBSTANCES = dict(wash='lime-plaster')
FORMS = {PRODUCT: form(PRODUCT, 'Volcanic masonry dwelling with a white barrel vault.',
                       (5.6, 4.4, 7.4), VARIANTS, KINDS, size=SIZE,
                       lines={'vault': PROFILES})}
DOOR, HEAD, FLOOR, SKIN = .92, 1.94, .12, .70


class Dammuso(Composer):
    module = sys.modules[__name__]
    SIZE = (3.8, 11.)

    def compose(self):
        w = number(self.w, 'width', *SIZE['width'])
        h = number(self.h, 'height', *SIZE['height'])
        d = number(self.d, 'depth', *SIZE['depth'])
        profile = verse(self.request)['vault']
        warm = self.variant == VARIANTS[1]
        stone = (99, 74, 63) if warm else (69, 67, 66)
        pale = (236, 222, 193) if warm else (239, 237, 224)
        self.PALETTE = dict(end=(*stone, 255), floor=(92, 86, 75, 255),
                            vault=(*stone, 255), wash=(*pale, 255), gutter=(*pale, 255))
        x, z = w/2, d/2
        rise = {'low-vault': .95, 'high-vault': 1.46}[profile]*self.vary('vault-rise', .07)
        spring = h-rise
        radius = x-.26
        inner_radius = x-SKIN
        angles = [pi*i/12 for i in range(13)]
        opening = self.pick('entry-offset', (-.22, 0., .22))
        self.slab('floor', -x,x,-z,z,0,FLOOR,module=.62)

        def run(a, b, c, e, low, high, face, side=False):
            if high <= low:
                return
            first, last = (c,e) if side else (a,b)
            for i,(y0,y1) in enumerate(_bond(low,high,ceil((high-low)/.28),False)):
                for u,v in _bond(first,last,ceil((last-first)/.61),bool(i%2)):
                    jitter = self.pick(f'stone-{self.counts["wall"]}', (-15,-8,-2,5,13,20))
                    self.PALETTE['wall'] = tuple(k+jitter for k in stone)+(255,)
                    self.member('wall', *((a,b,y0,y1,u,v) if side else (u,v,y0,y1,c,e)),
                                face=face, course=i)

        run(-x,-x+SKIN,-z+SKIN,z-SKIN,FLOOR,spring,'left',True)
        run(x-SKIN,x,-z+SKIN,z-SKIN,FLOOR,spring,'right',True)
        run(-x,x,z-SKIN,z,FLOOR,spring,'rear')
        l,r = opening-DOOR/2, opening+DOOR/2
        head = FLOOR+HEAD
        run(-x,l,-z,-z+SKIN,FLOOR,head,'front')
        run(r,x,-z,-z+SKIN,FLOOR,head,'front')
        run(-x,l-.08,-z,-z+SKIN,head,head+.15,'front')
        run(r+.08,x,-z,-z+SKIN,head,head+.15,'front')
        self.member('wall',l-.08,r+.08,head,head+.15,-z,-z+SKIN,
                    face='front', unit='lintel')
        run(-x,x,-z,-z+SKIN,head+.15,spring,'front')

        def arc(angle, span, lift):
            return span*cos(angle), spring+lift*(0. if angle in (0., pi) else sin(angle))

        def solid(role, points, a,b, **tags):
            self.mesh(role, oriented_profile(points,b-a,'x',0,(a+b)/2), **tags)

        # Infilled ends close the cavity, while the intermediate bays stay hollow.
        inner = [arc(t,inner_radius,rise-.25) for t in angles]
        for end in (-1,1):
            a,b = sorted((end*z,end*(z-SKIN)))
            for (u, yu), (v, yv) in zip(inner, inner[1:]):
                points = list(dict.fromkeys([(u, spring), (v, spring), (v, yv), (u, yu)]))
                solid('end', points,a,b, face=end)
        for i,(t,u) in enumerate(zip(angles, angles[1:])):
            for bay,(a,b) in enumerate(_bond(-z,z,ceil(d/.78),bool(i%2))):
                solid('vault', [arc(t,inner_radius,rise-.25), arc(t,radius-.045,rise-.055),
                                arc(u,radius-.045,rise-.055), arc(u,inner_radius,rise-.25)],
                      a,b, unit='voussoir', strip=i, bay=bay)
        # Make the water-shedding coat continuous along the length.
        outer = [arc(t,radius,rise) for t in angles]
        bed = [arc(t,radius-.045,rise-.055) for t in angles]
        solid('wash', outer+bed[::-1],-z,z)
        # Low upstands catch runoff along both feet of the curved roof.
        for side in (-1,1):
            for unit,(a,b) in enumerate(_bond(-z,z,ceil(d/.68),False)):
                section = [(radius, 0), (x, 0), (x, .12), (x-.07, .12),
                           (x-.07, .025), (radius, .025)]
                solid('gutter', [(side*u, spring+y) for u,y in section], a,b,
                      side=side, segment=unit)
        return self.document(dict(profile=profile, spring=spring, entry_offset=opening))


def build_document(request):
    return Dammuso(request).compose()


def random_controls(product, rng):
    return roll(FORMS[product], rng)


def rule_checks(document, form):
    design = Dammuso(document.request)
    offset = design.pick('entry-offset', (-.22, 0., .22))
    blocked = [p.id for p in document.placements if p.role == 'wall'
               and p.parameters['face'] == 'front'
               and abs(p.position[0]-offset)-p.dimensions[0]/2 < DOOR/2-1e-7
               and p.position[1]-p.dimensions[1]/2 < FLOOR+HEAD-1e-7]
    lintels = [p for p in document.placements if p.role == 'wall' and p.parameters.get('unit') == 'lintel']
    yield ('clear_dammuso_entry', len(lintels) == 1 and not blocked,
           'The recessed entry is clear below its lintel.', 'The entry is blocked or unlintelled.', blocked)
    for role,key,groups in [('vault','strip',range(12)), ('gutter','side',(-1,1))]:
        spans = {group: [] for group in groups}
        for p in document.placements:
            if p.role == role:
                z, half = p.position[2], p.dimensions[2]/2
                spans[p.parameters[key]].append((z-half,z+half))
        def continuous(intervals):
            cursor = -design.d/2
            for a,b in sorted(intervals):
                if abs(a-cursor) > 1e-7:
                    return False
                cursor = b
            return abs(cursor-design.d/2) < 1e-7
        yield (f'dammuso_{role}_continuity', all(map(continuous,spans.values())),
               f'Every {role} run is continuous.', f'A {role} run has gaps or overlaps.', [])
