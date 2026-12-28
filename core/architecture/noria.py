"""Timber river noria with twin rims, scoop boxes and a raised headrace."""
from math import ceil, cos, pi, sin
import sys

import trimesh

from .historic import Composer, _bond, number
from .schema import ArchitectInfo
from .sonnet import form, roll, verse

ARCHITECT = ArchitectInfo('noria', '1.0.0', 'Andalusi River Noria Architect')
PRODUCT = STYLE = 'andalusi-river-noria'
SIZE = dict(width=(3.4, 5.4), height=(5., 7.), depth=(5., 9.))
VARIANTS = ('honey-limestone-oak', 'pale-limestone-dark-oak')
PROFILES = ('close-scoops', 'wide-scoops')
KINDS = dict(footing='foundation', pier='column', axle='beam', hub='beam', spoke='beam',
             rim='beam', rung='beam', paddle='detail', scoop='detail', channel='beam')
DEFAULT_SUBSTANCE = 'oak'
SUBSTANCES = dict.fromkeys(('footing', 'pier', 'channel'), 'limestone')
FORMS = {PRODUCT: form(PRODUCT, 'Twin-rim timber scoop wheel on coursed stone piers.',
                       (4.2, 6., 7.), VARIANTS, KINDS, lines={'scoops': PROFILES}, size=SIZE)}


class Noria(Composer):
    module = sys.modules[__name__]
    SIZE = (3.4, 9.)
    TIMBER_KINDS = frozenset({'beam'})

    def compose(self):
        w, h, d = (number(v, key, *SIZE[key]) for key, v in zip(SIZE, (self.w, self.h, self.d)))
        r = min(d*.44, h*.46) * self.vary('wheel-radius', .035)
        cy = h-r
        half = .48
        stride = .58 if verse(self.request)['scoops'] == PROFILES[0] else .82
        count = 4 * ceil(2*pi*r/(4*stride))
        step = 2*pi/count
        wood, stone, trim = (((112,74,43,255), (200,171,124,255), (154,104,58,255))
                             if self.variant == VARIANTS[0] else
                             ((64,47,35,255), (204,200,179,255), (104,72,47,255)))
        self.PALETTE = dict.fromkeys(KINDS, wood)
        self.PALETTE.update(dict.fromkeys(SUBSTANCES, stone), scoop=trim)

        # Deep bankside strip foundations support two independent bearing piers.
        for sign in (-1, 1):
            a, b = sorted((sign*(w/2-.72), sign*w/2))
            for u, v in _bond(-d/2,d/2,ceil(d/.72),False):
                self.member('footing',a,b,0,.23,u,v,side=sign)
            courses = ceil((cy-.23)/.29)
            for i, (lo, hi) in enumerate(_bond(.23,cy,courses,False)):
                for u, v in _bond(-.40,.40,2,i%2):
                    self.member('pier',a+.04,b-.04,lo,hi,u,v,side=sign,course=i)
            self.member('hub',sign*half-.14,sign*half+.14,cy-.23,cy+.23,-.23,.23)
        self.member('axle',-w/2+.14,w/2-.14,cy-.11,cy+.11,-.11,.11)

        def block(role, theta, x, radial, tangent, dims, **params):
            pose = trimesh.transformations.rotation_matrix(theta, (1,0,0))
            pose[:3, 3] = (x, cy+radial*cos(theta)-tangent*sin(theta),
                            radial*sin(theta)+tangent*cos(theta))
            self.mesh(role, trimesh.creation.box(extents=dims, transform=pose), **params)

        def rim(theta, x, **params):
            # Straight timber segments with mitred ends form the two polygonal rims.
            points = [(rho*cos(t),rho*sin(t)) for rho,t in
                      ((r,theta),(r,theta+step),(r-.19,theta+step),(r-.19,theta))]
            vertices = [(xx, cy+y, z) for xx in (x-.085,x+.085) for y,z in points]
            faces = [(0,2,1),(0,3,2),(4,5,6),(4,6,7)]
            for j in range(4):
                k = (j+1)%4
                faces.extend(((j,k,k+4),(j,k+4,j+4)))
            mesh = trimesh.Trimesh(vertices=vertices,faces=faces,process=False)
            mesh.fix_normals()
            self.mesh('rim',mesh,**params)

        for i in range(count):
            t = i*step
            for sign in (-1, 1):
                rim(t,sign*half,station=i,side=sign)
                if i%2 == 0:
                    block('spoke',t,sign*half,r/2,0,(.12,r-.18,.12),station=i)
            mid = t+step/2
            rr = (r-.11)*cos(step/2)
            block('rung',mid,0,rr-.025,0,(1.16,.16,.13),station=i)
            if i % 2 == 0:
                block('paddle',mid,0,rr-.16,-.045,(.94,.27,.055),station=i)
            # Each open wooden scoop has a tangential intake and an
            # outboard opening directed toward the raised stone receiver.
            block('scoop',mid,.15,rr-.12,0,(1.05,.045,.22),station=i,part='floor')
            block('scoop',mid,-.35,rr-.062,0,(.05,.14,.22),station=i,part='cheek')
            block('scoop',mid,.15,rr-.062,-.09,(.95,.14,.04),station=i,part='back')

        # Receiver sits outboard of the wheel, just below the scoop outlet.
        # A masonry abutment carries it at the positive bank end.
        lip = h-.46
        for lo, hi in _bond(cy,lip-.14,ceil((lip-.14-cy)/.27),False):
            self.member('pier',w/2-.65,w/2-.09,lo,hi,-.34,.34,side=1)
        for a,b in _bond(.70,w/2,ceil((w/2-.70)/.65),False):
            self.member('channel',a,b,lip-.14,lip,-.32,.32,part='bed')
            for c,e in ((-.32,-.24),(.24,.32)):
                self.member('channel',a,b,lip,lip+.14,c,e,part='wall')
        return self.document(dict(stations=count, radius=r, axle_height=cy, channel_height=lip))


def build_document(request):
    return Noria(request).compose()


def random_controls(product, rng):
    return roll(FORMS[product], rng)


def rule_checks(document, form):
    roles = {'axle', 'hub', 'spoke', 'rim', 'rung', 'paddle', 'scoop', 'channel', 'pier'}
    def members(doc):
        return {p.id: p for p in doc.placements if p.role in roles}
    expected, actual = members(build_document(document.request)), members(document)
    bad = sorted(k for k in expected.keys() | actual.keys() if expected.get(k) != actual.get(k))
    yield ('noria_lift_path', not bad, 'Twin rims, scoop stations, bearings and receiver are in place.',
           'A wheel, bearing or receiver member is missing or displaced.', bad)
