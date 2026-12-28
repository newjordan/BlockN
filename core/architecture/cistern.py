"""Byzantine cistern cutaway with masonry groin vaults over a pier grid."""
import math
import sys
from collections import Counter

import trimesh

from .historic import Composer, _bond, number, oriented_profile
from .schema import ArchitectInfo
from .sonnet import form, roll

ARCHITECT = ArchitectInfo('cistern', '1.0.0', 'Byzantine Groin Vault Cistern Architect')
PRODUCT = STYLE = 'byzantine-groin-vault-cistern'
SIZE = {'width': (8, 24), 'height': (4.4, 9), 'depth': (8, 30)}
VARIANTS = ('rose-brick-and-marble', 'dark-brick-and-limestone')
KINDS = dict(floor='floor', wall='wall', pier='wall', capital='wall', lintel='wall', vault='roof')
DEFAULT_SUBSTANCE = 'fired-clay-brick'
SUBSTANCES = dict(floor='limestone', pier='marble', capital='marble', lintel='limestone')
FORMS = {PRODUCT: form(PRODUCT, 'Brick groin vaults on an open pier grid in a Byzantine cistern.',
                       (11, 5.6, 15), VARIANTS, KINDS, lines={}, size=SIZE)}
FLOOR = .18
SHELL = .23
WALL = .40


def courses(axis, span, other_span, rise):
    """Sample an elliptical barrel by angle so ribs do not flatten at springing."""
    n = math.ceil(math.pi/2 * max(span, other_span, rise) / .32)
    nodes = [(span*math.sin(math.pi*i/(2*n)), rise*math.cos(math.pi*i/(2*n)))
             for i in range(n)]
    # Break the springer joint without changing the line of the groin.
    if axis == 'x':
        u, y = nodes[-1]
        nodes.append(((u+span)/2, y/2))
    return nodes + [(span, 0)]


def brick_joints(k, bands, along, across):
    count = math.ceil(across*(1-bands[k][0]/along)/.52)
    return _bond(0,1,count,k%2)


def brick_mesh(plan):
    """Closed wedge with matching diagonal joints and no zero-area end faces."""
    n = len(plan)
    points = plan + [(x, y+SHELL, z) for x,y,z in plan]
    faces = [(0, i+1, i) for i in range(1,n-1)] + [(n,n+i,n+i+1) for i in range(1,n-1)]
    for i in range(n):
        j = (i+1) % n
        faces.extend(((i,j,n+j),(i,n+j,n+i)))
    mesh = trimesh.Trimesh(vertices=points, faces=faces, process=False)
    if mesh.volume < 0:
        mesh.invert()
    return mesh


class Cistern(Composer):
    module = sys.modules[__name__]
    SIZE = (4.4, 30)

    def layout(self):
        for name, value in zip(SIZE, (self.w,self.h,self.d)):
            number(value, name, *SIZE[name])
        pitch = 4.6 * self.vary('bay-pitch', .09)
        nx, nz = (max(2, math.ceil(span/pitch)) for span in (self.w,self.d))
        rise = min(self.h-2.75, min(self.w/nx,self.d/nz)*.46*self.vary('vault-rise', .10))
        return nx, nz, self.h-rise-SHELL, rise

    def substance(self, role, kind):
        if role in ('pier','capital') and self.variant == VARIANTS[1]:
            return 'limestone'
        return super().substance(role, kind)

    def compose(self):
        nx,nz,spring,rise = self.layout()
        xs = [-self.w/2 + self.w*i/nx for i in range(nx+1)]
        zs = [-self.d/2 + self.d*j/nz for j in range(nz+1)]
        hx,hz = self.w/(2*nx), self.d/(2*nz)
        dark = self.variant == VARIANTS[1]
        self.PALETTE = dict(floor=(127,125,112,255), pier=(181,170,149,255),
                            capital=(204,191,170,255), wall=(120,83,69,255),
                            vault=(132,72,54,255) if dark else (177,112,90,255))

        def wall(a,b,c,d,lo,hi,axis):
            rows = math.ceil((hi-lo)/.30)
            for k,(y0,y1) in enumerate(_bond(lo,hi,rows,False)):
                for l,r in _bond(a,b,math.ceil((b-a)/.68),k%2):
                    self.member('wall', *((l,r,y0,y1,c,d) if axis == 'x' else (c,d,y0,y1,l,r)))

        for a,b in _bond(xs[0],xs[-1],math.ceil(self.w/.85),False):
            for c,d in _bond(zs[0],zs[-1],math.ceil(self.d/.9),False):
                self.member('floor',a,b,0,FLOOR,c,d)
        for a,b in ((xs[0],xs[0]+WALL),(xs[-1]-WALL,xs[-1])):
            wall(zs[0]+WALL,zs[-1]-WALL,a,b,FLOOR,spring,'z')
        door = (xs[0]+xs[1])/2
        for a,b in ((xs[0],door-.55),(door+.55,xs[-1])):
            wall(a,b,zs[0],zs[0]+WALL,FLOOR,spring,'x')
        self.member('lintel',door-.69,door+.69,2.10,2.32,zs[0],zs[0]+WALL)
        wall(door-.55,door+.55,zs[0],zs[0]+WALL,2.32,spring,'x')
        wall(xs[0],xs[-1],zs[-1]-WALL,zs[-1],FLOOR,spring,'x')

        for i,x in enumerate(xs[1:-1],1):
            for j,z in enumerate(zs[1:-1],1):
                for a,b in _bond(FLOOR,spring-.26,math.ceil((spring-.26-FLOOR)/.78),False):
                    self.member('pier',x-.24,x+.24,a,b,z-.24,z+.24)
                self.member('capital',x-.35,x+.35,spring-.26,spring,z-.35,z+.35,node=(i,j))

        for i,(xa,xb) in enumerate(zip(xs,xs[1:])):
            for j,(za,zb) in enumerate(zip(zs,zs[1:])):
                cx,cz = (xa+xb)/2,(za+zb)/2
                for axis, along, across in (('x',hx,hz),('z',hz,hx)):
                    bands = courses(axis,along,across,rise)
                    for sign in (-1,1):
                        for side in (-1,1):
                            perimeter = (j == (0 if side<0 else nz-1) if axis == 'x'
                                         else i == (0 if side<0 else nx-1))
                            for k,((u,y),(v,h)) in enumerate(zip(bands,bands[1:])):
                                # The diagonal clips each barrel course at the groin.
                                # Each course breaks joints with its neighbor.
                                def point(t, height, f):
                                    cross = across * (t/along + f*(1-t/along)) * side
                                    return ((cx+sign*t,spring+height,cz+cross) if axis == 'x'
                                            else (cx+cross,spring+height,cz+sign*t))
                                for l,r in brick_joints(k,bands,along,across):
                                    plan = [point(u,y,l),point(u,y,r),point(v,h,r)]
                                    if h > 0:
                                        plan.append(point(v,h,l))
                                    self.mesh('vault',brick_mesh(plan),bay=(i,j),sector=(axis,sign,side),course=k)
                                if perimeter:
                                    a,b = (cx if axis == 'x' else cz) + sign*u, (cx if axis == 'x' else cz) + sign*v
                                    edge = (cz if axis == 'x' else cx) + side*across
                                    poly = [(a,spring),(b,spring)]
                                    if h > 0:
                                        poly.append((b,spring+h))
                                    poly.append((a,spring+y))
                                    self.mesh('wall',oriented_profile(poly,WALL,axis,0,edge-side*WALL/2))
        return self.document({'bay_grid': [nx,nz], 'vault_rise': rise, 'springing': spring})


def substances_for(form):
    return {DEFAULT_SUBSTANCE, *SUBSTANCES.values()}


def build_document(request):
    return Cistern(request).compose()


def random_controls(product,rng):
    return roll(FORMS[product],rng)


def rule_checks(document,form):
    c = Cistern(document.request)
    nx,nz,_,rise = c.layout()
    expected = Counter()
    for axis,along,across in (('x',c.w/(2*nx),c.d/(2*nz)),('z',c.d/(2*nz),c.w/(2*nx))):
        bands = courses(axis,along,across,rise)
        for k in range(len(bands)-1):
            count = len(brick_joints(k,bands,along,across))
            for i in range(nx):
                for j in range(nz):
                    for sign in (-1,1):
                        for side in (-1,1):
                            expected[(i,j),(axis,sign,side),k] = count
    vaults = [p for p in document.placements if p.role == 'vault']
    actual = Counter((tuple(p.parameters.get('bay',())),tuple(p.parameters.get('sector',())),
                      p.parameters.get('course')) for p in vaults)
    yield ('groin_courses', actual == expected, 'Every bay has complete vault courses.',
           'A vault course has missing or repeated bricks.', [p.id for p in vaults])
    x = -c.w/2+c.w/(2*nx)
    blocked = [p.id for p in document.placements if all(
        abs(a-b) < half+size/2-1e-6 for a,b,half,size in
        zip((x,1.12,c.d/(2*nz)-c.d/2),p.position,(.49,.90,c.d/(2*nz)+.01),p.dimensions))]
    yield ('cistern_entry', not blocked, 'The access opening leads into the first bay.',
           'The access opening or its approach is blocked.', blocked)
