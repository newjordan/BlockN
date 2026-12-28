"""Milanese commercial passage: masonry side ranges under an iron-and-glass vault."""
from collections import Counter
from math import ceil, cos, pi, sin
import sys

from .historic import oriented_profile
from .schema import ArchitectInfo
from .sonnet import Poem, controls_for, form

ARCHITECT = ArchitectInfo('milangalleria', '1.0.0', 'Milanese Iron-and-Glass Galleria Architect')
PRODUCT = STYLE = 'milanese-glazed-galleria'
VARIANTS = ('cream-and-verdigris', 'rose-and-charcoal')
FRAMES = ('open-ribs', 'tied-ribs')
SIZE = dict(width=(10., 22.), height=(10., 19.), depth=(16., 68.))
KINDS = dict(paving='floor', pier='column', plinth='foundation', capital='capital',
             lintel='beam', frieze='wall', impost='beam', rib='roof', purlin='beam',
             glazing='roof', glazing_bar='beam', tie='beam', tie_coupler='beam')
DEFAULT_SUBSTANCE = 'limestone'
SUBSTANCES = dict.fromkeys(('rib', 'purlin', 'tie', 'tie_coupler', 'lintel', 'glazing_bar'),
                          'wrought-iron')
SUBSTANCES['glazing'] = 'window-glass'
FORMS = {PRODUCT: form(PRODUCT, 'A straight Milanese shopping passage with glazed barrel roof.',
                       (14., 13., 28.), VARIANTS, set(KINDS)-{'tie', 'tie_coupler'}, size=SIZE,
                       lines={'frame': FRAMES})}
random_controls = controls_for(sys.modules[__name__])
FRAME = .23


class MilanGalleria(Poem):
    module = sys.modules[__name__]
    SIZE = (10., 68.)

    def layout(self):
        bays = ceil(self.d/(4.5*self.vary('bay-pitch', .10)))
        rise = min(self.h*.41, self.w*.40)*self.vary('vault-rise', .08)
        strips = 2*ceil(self.w/.92)
        return bays, rise, strips

    def compose(self):
        bays, rise, strips = self.layout()
        spring, radius = self.h-rise, self.w/2-.46
        rose = self.variant == VARIANTS[1]
        stone = (187, 135, 119, 255) if rose else (223, 201, 161, 255)
        iron = (51, 53, 63, 255) if rose else (49, 91, 78, 255)
        trim = (226, 188, 156, 255) if rose else (243, 222, 188, 255)
        self.PALETTE = dict.fromkeys(KINDS, stone)
        self.PALETTE.update(dict.fromkeys(('rib', 'purlin', 'tie', 'tie_coupler', 'lintel', 'glazing_bar'), iron),
                            plinth=trim, capital=trim, impost=trim,
                            paving=(147, 127, 115, 255),
                            glazing=(170, 202, 228, 105) if rose else (161, 212, 198, 105))
        stations = [self.d*(i/bays-.5) for i in range(bays+1)]
        frames = [(max(stations[0], z-FRAME/2), min(stations[-1], z+FRAME/2)) for z in stations]

        def roof(role, a, b, inner, outer, z0, z1, **tags):
            def point(t, inset):
                return ((radius-inset)*cos(t), spring+(rise-inset)*sin(t))
            polygon = [point(a, outer), point(b, outer), point(b, inner), point(a, inner)]
            self.mesh(role, oriented_profile(polygon, z1-z0, 'x', 0., (z0+z1)/2), **tags)

        angles = [pi*i/strips for i in range(strips+1)]
        for i, (a, b) in enumerate(frames):
            for k, (t, u) in enumerate(zip(angles, angles[1:])):
                roof('rib', t, u, .245, .043, a, b, frame=i, strip=k)
            if self.line('frame') == FRAMES[1]:
                for side, (x0, x1) in enumerate(((-radius, 0.), (0., radius))):
                    self.member('tie', x0, x1, spring-.20, spring-.07, a, b, frame=i, half=side)
                self.member('tie_coupler', -.20, .20, spring-.23, spring-.04, a, b, frame=i)
        for i, (a, b) in enumerate(zip(stations, stations[1:])):
            self.slab('paving', -self.w/2, self.w/2, a, b, 0., .14, module=1.45, bay=i)
            za, zb = frames[i][1], frames[i+1][0]
            for k, (t, u) in enumerate(zip(angles, angles[1:])):
                mid = (a+b)/2
                for pane, (p0, p1) in enumerate(((a, mid), (mid, b))):
                    roof('glazing', t, u, .043, 0., p0, p1, bay=i, strip=2*k+pane)
                roof('glazing_bar', t, u, .092, .022, mid-.035, mid+.035, bay=i, strip=k)
            for k, t in enumerate(angles[1:-1], 1):
                roof('purlin', t-.065/radius, t+.065/radius, .125, .018, za, zb, bay=i, strip=k)
            for side in (-1, 1):
                def wall(role, x0, x1, y0, y1, z0, z1, **tags):
                    self.member(role, side*x0, side*x1, y0, y1, z0, z1, side=side, **tags)

                wall('lintel', radius-.20, self.w/2, 3.50, 3.81, a, b, bay=i)
                x0, x1 = radius-.15, self.w/2-.06
                self.ashlar('frieze', (side*(x0+x1)/2, (3.81+spring-.34)/2, (a+b)/2),
                            (x1-x0, spring-.34-3.81, b-a), axis='z', side=side, bay=i)
                for z0, z1 in ((a, (a+b)/2), ((a+b)/2, b)):
                    wall('impost', radius-.27, self.w/2, spring-.34, spring+.065, z0, z1, bay=i)
                for j in ((i, i+1) if i == 0 else (i+1,)):
                    z0 = max(stations[0], min(stations[j]-.43, stations[-1]-.86))
                    z1 = z0+.86
                    wall('plinth', radius-.34, self.w/2, .14, .54, z0, z1, frame=j)
                    wall('pier', radius-.23, self.w/2-.05, .54, 3.23, z0+.07, z1-.07, frame=j)
                    wall('capital', radius-.35, self.w/2, 3.23, 3.50, z0, z1, frame=j)
        return self.document(dict(bays=bays, vault_spring=spring, vault_rise=rise,
                                  glazing_strips=strips, side_opening_height=3.36))


def build_document(request):
    return MilanGalleria(request).compose()


def rule_checks(document, _form):
    gallery = MilanGalleria(document.request)
    bays, rise, strips = gallery.layout()
    for role, key, station_count, strip_count, strip_start in (
        ('rib', 'frame', bays+1, strips, 0), ('glazing', 'bay', bays, 2*strips, 0),
        ('glazing_bar', 'bay', bays, strips, 0),
        ('purlin', 'bay', bays, strips-1, 1),
    ):
        found = Counter((p.parameters.get(key), p.parameters.get('strip'))
                        for p in document.placements if p.role == role)
        expected = dict.fromkeys(((i, j) for i in range(station_count)
                                  for j in range(strip_start, strip_start+strip_count)), 1)
        yield (role+'_layout', found == expected, f'All {role} pieces are present.',
               f'The {role} grid has missing or duplicate pieces.', [])
    ties = Counter(p.parameters.get('frame') for p in document.placements if p.role == 'tie')
    couplers = Counter(p.parameters.get('frame') for p in document.placements if p.role == 'tie_coupler')
    tied = gallery.line('frame') == FRAMES[1]
    yield ('frame_type', ties == (dict.fromkeys(range(bays+1), 2) if tied else {})
           and couplers == (dict.fromkeys(range(bays+1), 1) if tied else {}), 'Tie layout matches the selected framing.',
           'Incorrect tie layout.', [])
    half = gallery.w/2-.82
    blocked = [p.id for p in document.placements if p.role != 'paving'
               and abs(p.position[0])-p.dimensions[0]/2 < half-1e-7
               and p.position[1]-p.dimensions[1]/2 < gallery.h-rise-.35]
    yield ('open_passage', not blocked, 'The central passage is open end to end.',
           'A member intrudes into the central passage.', blocked)
