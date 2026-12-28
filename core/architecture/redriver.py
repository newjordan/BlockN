"""Red River frame: stacked tenoned timbers between upright, grooved posts."""
from math import ceil
import sys

from core.architectural_geometry import extrude_profile

from .historic import Composer, _bond, number, oriented_profile
from .schema import ArchitectInfo
from .sonnet import form, roll, verse

ARCHITECT = ArchitectInfo('redriver', '1.0.0', 'Red River Frame Architect')
PRODUCT = STYLE = 'red-river-frame-house'
SIZE = dict(width=(5, 8), height=(4.6, 6.4), depth=(7, 17))
VARIANTS = ('honey-timber', 'silver-timber')
PROFILES = ('center-entry', 'end-entry')
KINDS = dict(foot='wall', sill='beam', floor='floor', post='post', jamb='post',
             infill='wall', plate='beam', tie='beam', rafter='beam', sheathing='roof', shingle='roof',
             ridge='roof', gable='wall', sash='beam', door='door', step='wall')
DEFAULT_SUBSTANCE = 'softwood'
SUBSTANCES = dict(foot='granite', step='granite')
FORMS = {PRODUCT: form(PRODUCT, 'Red River frame house with tenoned log infill and a shingled gable roof.',
                       (6, 5.4, 10), VARIANTS, KINDS, size=SIZE, lines={'entry': PROFILES})}
FLOOR, DOOR, WINDOW = .47, .92, .84


class RedRiver(Composer):
    module = sys.modules[__name__]
    SIZE = (4.6, 17)

    def layout(self):
        w, h, d = (number(v, k, *SIZE[k]) for k, v in zip(SIZE, (self.w, self.h, self.d)))
        x, z = w/2-.38, d/2-.34
        bays = max(3, ceil(2*z/(2.58*self.vary('bay-pitch', .07))))
        stations = tuple(-z+2*z*i/bays for i in range(bays+1))
        entry = bays//2 if verse(self.request)['entry'] == PROFILES[0] else 0
        pitch = min(.54*self.vary('roof-pitch', .08), (h-3.19)/x)
        return x, z, stations, entry, pitch

    def compose(self):
        x, z, stations, entry, pitch = self.layout()
        silver = self.variant == VARIANTS[1]
        wood = (143, 129, 108) if silver else (164, 115, 72)
        self.PALETTE = dict.fromkeys(KINDS, wood+(255,))
        self.PALETTE.update(foot=(118, 117, 111, 255), step=(136, 129, 115, 255),
                            post=(99, 83, 68, 255) if silver else (112, 72, 43, 255),
                            jamb=(86, 102, 96, 255) if silver else (219, 200, 154, 255),
                            sash=(119, 140, 129, 255) if silver else (224, 211, 176, 255),
                            door=(68, 85, 81, 255) if silver else (134, 62, 43, 255),
                            shingle=(94, 95, 89, 255) if silver else (104, 77, 58, 255))
        self.PALETTE['ridge'] = self.PALETTE['shingle']

        def roof(u):
            return self.h-.055-pitch*abs(u)

        top = roof(x)-.18

        def timber(role, axis, a, b, cross, half, lo, hi, **tags):
            if axis == 'x':
                self.member(role, a, b, lo, hi, cross-half, cross+half, **tags)
            else:
                self.member(role, cross-half, cross+half, lo, hi, a, b, **tags)

        # Horizontal section of a continuous post with two opposed grooves.
        post_section = [(-.13,-.13),(.13,-.13),(.13,-.047),(.075,-.047),(.075,.047),
                        (.13,.047),(.13,.13),(-.13,.13),(-.13,.047),(-.075,.047),
                        (-.075,-.047),(-.13,-.047)]

        def post(axis, at, cross, face):
            mesh = extrude_profile(post_section, top-FLOOR)
            a, b, y = mesh.vertices.T.copy()
            if axis == 'z':
                mesh.vertices = list(zip(cross+b, y+(top+FLOOR)/2, at+a))
            else:
                mesh.vertices = list(zip(at+a, y+(top+FLOOR)/2, cross+b))
            if mesh.volume < 0:
                mesh.invert()
            self.mesh('post', mesh, face=face, groove_depth=.055)

        def stack(axis, a, b, cross, low, high, ends, **tags):
            for row, (lo, hi) in enumerate(_bond(low, high, ceil((high-low)/.245), False)):
                shade = self.pick(f'{tags}-{row}', (-9,-4,0,5,9))
                self.PALETTE['infill'] = tuple(c+shade for c in wood)+(255,)
                timber('infill', axis, a, b, cross, .089, lo, hi-.007, course=row, **tags)
                for u, sign in zip((a,b), (-1,1)):
                    if sign in ends:
                        l,r = sorted((u,u+sign*.054))
                        timber('infill', axis, l,r,cross,.046,lo,hi-.007,tenon=True,course=row,**tags)

        end_stations = (-x, 0, x)
        for face, axis, grid, cross in [('front','z',stations,-x), ('back','z',stations,x),
                                       ('south','x',end_stations,-z), ('north','x',end_stations,z)]:
            timber('sill',axis,grid[0]-.13,grid[-1]+.13,cross,.13,.32,FLOOR,face=face)
            timber('plate',axis,grid[0]-.13,grid[-1]+.13,cross,.13,top,top+.15,face=face)
            for u in grid[1:-1]:
                post(axis,u,cross,face)
            for i,(a,b) in enumerate(zip(grid,grid[1:])):
                tags = dict(face=face, bay=i)
                ends = {-1 if i else 0, 1 if i<len(grid)-2 else 0}
                door = face == 'front' and i == entry
                window = (face in ('front','back') and not door
                          and (face == 'front' or i%2 == 0))
                if not (door or window):
                    stack(axis,a+.13,b-.13,cross,FLOOR,top,ends,**tags)
                    continue
                center = (a+b)/2
                half = (DOOR if door else WINDOW)/2
                left,right = center-half,center+half
                low,high = (FLOOR,FLOOR+1.94) if door else (FLOOR+.77,FLOOR+1.86)
                stack(axis,a+.13,left-.075,cross,FLOOR,high,ends & {-1},**tags)
                stack(axis,right+.075,b-.13,cross,FLOOR,high,ends & {1},**tags)
                stack(axis,a+.13,b-.13,cross,high+.115,top,ends,**tags)
                for l,r in ((left-.075,left),(right,right+.075)):
                    timber('jamb',axis,l,r,cross,.116,low,high,**tags)
                timber('jamb',axis,left-.075,right+.075,cross,.116,high,high+.115,**tags)
                if door:
                    for l,r in _bond(left+.008,right-.008,5,False):
                        timber('door',axis,l,r-.004,-x-.045,.035,low,high-.015,**tags)
                    self.member('step',-x-.37,-x+.10,0,.22,left-.12,right+.12)
                    self.member('step',-x-.24,-x+.10,.22,.40,left-.08,right+.08)
                else:
                    stack(axis,left-.075,right+.075,cross,FLOOR,low-.09,set(),**tags)
                    timber('jamb',axis,left-.075,right+.075,cross,.135,low-.09,low,**tags)
                    for u in (left+.025,center,right-.025):
                        timber('sash',axis,u-.022,u+.022,cross,.032,low,high,**tags)
                    for y in (low+.026,(low+high)/2,high-.026):
                        timber('sash',axis,left,right,cross,.032,y-.022,y+.022,**tags)

        for u in (-x,x):
            for i,t in enumerate(stations):
                self.member('foot',u-.18,u+.18,0,.32,t-.16,t+.16,station=i)
                if i in (0,len(stations)-1):
                    self.member('post',u-.13,u+.13,FLOOR,top,t-.13,t+.13,corner=True)
        for a,b in _bond(-z-.13,z+.13,ceil((2*z+.26)/.24),False):
            self.member('floor',-x,x,FLOOR-.055,FLOOR,a,b)

        def slope(role, l,r,a,b,drop,thick,**tags):
            yl,yr = roof(l)-drop,roof(r)-drop
            self.mesh(role,oriented_profile([(l,yl-thick),(r,yr-thick),(r,yr),(l,yl)],
                                            b-a,'x',0,(a+b)/2),**tags)

        for i,t in enumerate(stations):
            self.member('tie',-x-.13,x+.13,top-.025,top+.135,t-.065,t+.065,station=i)
            for side in (-1,1):
                l,r = sorted((0,side*self.w/2))
                slope('rafter',l,r,t-.046,t+.046,.043,.135,station=i,side=side)
        for t in (-z,z):
            for side in (-1,1):
                l,r = sorted((0,side*(x+.13)))
                for a,b in _bond(l,r,ceil((r-l)/.22),False):
                    yl,yr = roof(a)-.19,roof(b)-.19
                    bottom = min(top+.149,yl-.008,yr-.008)
                    self.mesh('gable',oriented_profile([(a,bottom),(b,bottom),(b,yr),(a,yl)],
                                                       .168,'x',0,t))
        edge = self.w/2
        n = ceil((edge-.085)/.255)
        for side in (-1,1):
            for i in range(n):
                a,b = .085+(edge-.085)*i/n,min(edge,.085+(edge-.085)*(i+1)/n+.055)
                l,r = sorted((side*a,side*b))
                for j,(u,v) in enumerate(_bond(-self.d/2,self.d/2,ceil(self.d/.31),i%2)):
                    shade = self.pick(f'shingle-{side}-{i}-{j}', (-8,-3,0,5,10))
                    self.PALETTE['shingle'] = tuple(c+shade for c in self.PALETTE['ridge'][:3])+(255,)
                    slope('shingle',l,r,u,v-.004 if v < self.d/2 else v,0,.046,course=i,side=side)
            l,r = sorted((0,side*edge))
            for a,b in _bond(-self.d/2,self.d/2,ceil(self.d/.23),False):
                slope('sheathing',l,r,a,b,.046,.021,side=side)
            l,r = sorted((0,side*.135))
            for a,b in _bond(-self.d/2,self.d/2,ceil(self.d/.53),False):
                slope('ridge',l,r,a,b,-.055,.065,side=side)
        return self.document(dict(frame_bays=len(stations)-1, entry_bay=entry, door_width=DOOR))


def build_document(request):
    return RedRiver(request).compose()


def random_controls(product, rng):
    return roll(FORMS[product], rng)


def rule_checks(document, form):
    _, _, stations, entry, _ = RedRiver(document.request).layout()
    posts = [p for p in document.placements if p.role == 'post']
    good = (sum(p.parameters.get('groove_depth') == .055 for p in posts) == 2*len(stations)-2
            and sum(p.parameters.get('corner') is True for p in posts) == 4)
    yield ('red_river_frame',good,'Grooved intermediate posts and four corner posts frame the log panels.',
           'A frame post is missing or an extra post was placed.',[])
    a,b = stations[entry:entry+2]
    mid = (a+b)/2
    blocked = [p.id for p in document.placements if p.role == 'infill'
               and p.parameters.get('face') == 'front' and p.parameters.get('bay') == entry
               and abs(p.position[2]-mid)-p.dimensions[2]/2 < DOOR/2-1e-7
               and p.position[1]-p.dimensions[1]/2 < FLOOR+1.94-1e-7]
    yield ('red_river_opening',not blocked,'Infill leaves a fixed-width entrance.',
           'Log infill crosses the entrance.',blocked)
