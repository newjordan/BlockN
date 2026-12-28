"""Meiji giyōfū school: timber-built Western motifs and a central clock turret."""
from collections import Counter
from math import ceil, cos, sin, tau
import sys

from .historic import hull
from .schema import ArchitectInfo
from .sonnet import Poem, controls_for, form

ARCHITECT = ArchitectInfo('giyofu', '1.0.0', 'Giyōfū School Architect')
PRODUCT = STYLE = 'giyofu-clock-school'
VARIANTS = ('ivory-and-celadon', 'ochre-and-oxblood')
PROFILES = ('pyramid', 'flared-cap')
KINDS = dict(plinth='foundation', board='wall', trim='beam', sash='window', glass='window',
             floor='floor', column='column', baluster='railing', tile='roof', rafter='beam',
             clock='ornament', hand='ornament', cap='roof')
DEFAULT_SUBSTANCE = 'softwood'
SUBSTANCES = dict(plinth='granite', glass='window-glass', tile='slate', cap='copper-sheet',
                  clock='copper-sheet', hand='wrought-iron')
FORMS = {PRODUCT: form(PRODUCT, 'Two-storey clapboard school with a columned balcony and clock turret.',
                       (15., 11., 10.), VARIANTS, KINDS,
                       size=dict(width=(10., 24.), height=(10., 15.), depth=(8., 15.)),
                       lines={'tower-cap': PROFILES})}
random_controls = controls_for(sys.modules[__name__])
ENTRY, HEAD = 1.48, 2.28


class ClockSchool(Poem):
    module = sys.modules[__name__]
    SIZE = (8., 24.)

    def layout(self):
        x, front, back = self.w/2-.32, -self.d/2+1.70, self.d/2-.32
        step = 3.30*self.vary('bay-pitch', .08)
        return x, front, back, 2*ceil(x/step-.5)+1, ceil((back-front)/step)

    def compose(self):
        x, front, back, nx, nz = self.layout()
        eave, ridge = .60*self.h, .77*self.h
        mid = (front+back)/2
        base, balcony = .28, (eave+.28)/2
        dark = self.variant == VARIANTS[1]
        trim = (109, 50, 43, 255) if dark else (66, 119, 111, 255)
        board = (213, 175, 111, 255) if dark else (232, 223, 198, 255)
        self.PALETTE = dict.fromkeys(KINDS, trim)
        self.PALETTE.update(board=board, plinth=(143, 139, 130, 255), tile=(67, 75, 83, 255),
                            cap=(108, 72, 53, 255) if dark else (89, 137, 120, 255),
                            glass=(101, 151, 158, 155), clock=(245, 230, 193, 255), hand=(43, 40, 35, 255))
        self.slab('plinth', -x, x, front, back, 0., base, module=1.35)
        self.slab('floor', -x, x, front, back, balcony-.18, balcony, module=1.35)
        for side, a, b, face, count, sign in (
            ('front', -x, x, front, nx, 1), ('back', -x, x, back, nx, -1),
            ('left', front+.15, back-.15, -x, nz, 1), ('right', front+.15, back-.15, x, nz, -1),
        ):
            def put(role, l, r, low, top, offset=0., thickness=.145, **tags):
                u, v = sorted((face+sign*offset, face+sign*(offset+thickness)))
                coords = (l,r,low,top,u,v) if side in ('front','back') else (u,v,low,top,l,r)
                self.member(role, *coords, face=side, **tags)

            for level, (low, top) in enumerate(((base, balcony-.13), (balcony, eave))):
                for i in range(count):
                    l, r = a+(b-a)*i/count, a+(b-a)*(i+1)/count
                    center = (l+r)/2
                    axial = side == 'front' and i == count//2
                    half = ENTRY/2 if axial else .49
                    sill, head = (low, low+HEAD) if axial else (low+.78, low+2.30)
                    rows = ceil((top-low)/.19)
                    for j in range(rows):
                        y0, y1 = low+(top-low)*j/rows, low+(top-low)*(j+1)/rows
                        put('board', l, center-half, y0,y1, bay=i, storey=level)
                        put('board', center+half,r, y0,y1, bay=i, storey=level)
                        if y0 < sill:
                            put('board', center-half,center+half,y0,min(sill,y1), bay=i, storey=level)
                        if y1 > head:
                            put('board', center-half,center+half,max(head,y0),y1, bay=i, storey=level)
                    put('trim', center-half-.09, center+half+.09, head, head+.09, -.055, .08)
                    if not axial or level:
                        for c in (center-half+.035, center, center+half-.035):
                            put('sash', c-.035,c+.035,sill,head,.035,.10)
                        put('sash', center-half,center+half,sill+.67,sill+.74,.035,.10)
                        for l0, r0 in ((center-half+.07,center-.035), (center+.035,center+half-.07)):
                            put('glass', l0,r0,sill,head,.085,.025, storey=level, bay=i)
                    elif axial:
                        for c in (center-half-.04, center+half+.04):
                            put('trim', c-.04,c+.04,sill,head,-.055,.08)
            for u in (a+.09,b-.09):
                put('trim', u-.09,u+.09,base,eave,-.055,.09)

        edge = -self.d/2
        self.slab('plinth', -1.55,1.55,edge,front,0.,base,module=1.2)
        self.slab('floor', -1.55,1.55,edge,front,balcony-.20,balcony,module=1.2)
        for s in (-1,1):
            self.member('column', s*1.36-.10,s*1.36+.10,base,balcony-.20,edge+.09,edge+.29)
        for i in range(13):
            u = -1.44+.24*i
            self.member('baluster', u-.03,u+.03,balcony,balcony+.85,edge+.11,edge+.17)
        for s in (-1,1):
            for i in range(1,7):
                z = edge+.14+(front-edge-.14)*i/7
                self.member('baluster',s*1.44-.03,s*1.44+.03,balcony,balcony+.85,z-.03,z+.03)
            self.member('trim',s*1.44-.06,s*1.44+.06,balcony+.85,balcony+.94,edge+.08,front)
        self.member('trim', -1.50,1.50,balcony+.85,balcony+.94,edge+.08,edge+.20)

        w, z = self.w/2, self.d/2
        rx = w-1.8
        for zz in (front-.32, z):
            self.roof_plane('tile', [(-w,eave,zz),(w,eave,zz),(rx,ridge,mid),(-rx,ridge,mid)],
                            course=.32,piece=.52,rafter='rafter',roof='main')
        for s in (-1,1):
            self.roof_plane('tile', [(s*w,eave,front-.32),(s*w,eave,z),(s*rx,ridge,mid)],
                            course=.32,piece=.52,rafter='rafter',roof='main')

        half, cap = .83, self.h-.86
        turret_z = mid-.32
        for s in (-1,1):
            for t in (-1,1):
                u,v = s*(half-.09),turret_z+t*(half-.09)
                self.member('column',u-.09,u+.09,eave-.18,cap,v-.09,v+.09,turret=True)
        rows = ceil((cap-ridge+.22)/.17)
        for i in range(rows):
            low, top = (ridge-.22+(cap-ridge+.22)*k/rows for k in (i,i+1))
            for s in (-1,1):
                self.member('board', -half,half,low,top,turret_z+s*half-.055,turret_z+s*half+.055)
                self.member('board', s*half-.055,s*half+.055,low,top,turret_z-half,turret_z+half)
        y, face = (ridge+cap)/2-.02, turret_z-half-.052
        self.mesh('clock', hull([(.57*cos(tau*i/48), y+.57*sin(tau*i/48), zz)
                                 for i in range(48) for zz in (face-.05,face)]))
        for i in range(12):
            a = tau*i/12
            self.mesh('hand', hull([(r*sin(a)+s*cos(a),y+r*cos(a)-s*sin(a),zz)
                                    for r in (.46,.52) for s in (-.013,.013)
                                    for zz in (face-.064,face-.050)]), tick=i)
        minute = (self.request.seed % 12)*tau/12
        for i,(angle,length) in enumerate(((minute,.41),(tau/3+minute/12,.28))):
            self.mesh('hand', hull([(r*sin(angle)+s*cos(angle),y+r*cos(angle)-s*sin(angle),zz)
                                    for r in (-.045,length) for s in (-.022,.022)
                                    for zz in (face-.080,face-.048)]), hand=i)
        stations = [(cap,.99), (self.h,.035)]
        if self.line('tower-cap') == PROFILES[1]:
            stations.insert(1, (cap+.23,.53))
        for course, ((y0,r0),(y1,r1)) in enumerate(zip(stations,stations[1:])):
            for s in (-1,1):
                for axis in ('x','z'):
                    def point(u,v,y):
                        return (u,y,turret_z+v) if axis == 'z' else (v,y,turret_z+u)
                    corners = [point(-r0,s*r0,y0), point(r0,s*r0,y0),
                               point(r1,s*r1,y1),point(-r1,s*r1,y1)]
                    self.roof_plane('cap',corners,thickness=.045,course=.34,piece=.64,cap_stage=course)
        self.member('cap', -.045,.045,self.h-.05,self.h,turret_z-.045,turret_z+.045, ridge_cap=True)
        return self.document(dict(front_bays=nx, side_bays=nz, storeys=2))


def build_document(request):
    return ClockSchool(request).compose()


def rule_checks(document, _form):
    _, front, _, nx, _ = ClockSchool(document.request).layout()
    glazed = {p.parameters['bay'] for p in document.placements if p.role == 'glass'
              and p.parameters.get('face') == 'front' and p.parameters.get('storey') == 0}
    blocked = [p.id for p in document.placements if p.role in ('board','trim','column')
               and abs(p.position[0])-p.dimensions[0]/2 < ENTRY/2-1e-6
               and abs(p.position[2]-front-.05) < p.dimensions[2]/2
               and p.position[1]-p.dimensions[1]/2 < .28+HEAD-1e-6]
    yield ('axial_entry', glazed == set(range(nx))-{nx//2} and not blocked,
           'Paired sash bays flank an open axial entrance.', 'The sash rhythm or axial entry is broken.', blocked)
    parts = Counter((p.role, 'tick' in p.parameters) for p in document.placements if p.role in ('clock','hand'))
    yield ('clock_assembly', parts == {('clock',False):1,('hand',False):2,('hand',True):12},
           'The dial has two hands and twelve hour marks.', 'The clock assembly is incomplete.', [])
