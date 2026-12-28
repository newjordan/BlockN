"""Kinderdijk-inspired brick drainage mill, shown with its common sails bare."""
from dataclasses import replace
import math
import sys
from collections import Counter

from .historic import Composer, number, oriented_profile, sector_mesh
from .schema import ArchitectInfo
from .sonnet import form, roll

ARCHITECT = ArchitectInfo('poldermill', '1.0.0', 'Dutch Polder Mill Architect')
PRODUCT = STYLE = 'dutch-brick-polder-windmill'
SIZE = {'width': (8, 14), 'height': (15, 21), 'depth': (4.5, 7.5)}
VARIANTS = ('red-brick-and-green-cap', 'brown-brick-and-tarred-cap')
KINDS = dict(brick='wall', plinth='wall', sill='beam', cap='roof', shaft='beam',
             stock='beam', rail='beam', bar='beam')
DEFAULT_SUBSTANCE = 'fired-clay-brick'
SUBSTANCES = dict(plinth='limestone', sill='oak', cap='painted-timber', shaft='oak',
                  stock='oak', rail='softwood', bar='softwood')
FORMS = {PRODUCT: form(PRODUCT, 'Tapered brick drainage mill with a timber cap and four open lattice sails.',
                       (11, 17, 6), VARIANTS, KINDS, lines={}, size=SIZE)}
DOOR_TOP = 2.02
TOWER_SETBACK = .23


class PolderMill(Composer):
    module = sys.modules[__name__]
    SIZE = (4.5, 21)

    def layout(self):
        for name, value in zip(SIZE, (self.w, self.h, self.d)):
            number(value, name, *SIZE[name])
        radius = self.w/2
        axle = self.h-radius
        base = min(self.d*.49, radius*.69)
        neck = base*.70*self.vary('tower-batter', .085)
        curb = axle-.44
        first = radius*.33
        bays = math.ceil((radius-first)/(.54*self.vary('sail-bar-pitch', .08)))
        # Four positions around the axle, with the sail lattice on the same
        # leading side of each stock. The figure is a parked, clothless rotor.
        return radius, axle, base, neck, curb, first, bays

    def compose(self):
        radius, axle, base, neck, curb, first, bays = self.layout()
        green = self.variant == VARIANTS[0]
        self.PALETTE = dict(brick=(157,83,59,255) if green else (114,82,67,255),
                            plinth=(144,141,124,255), cap=(56,91,73,255) if green else (58,56,51,255),
                            sill=(92,65,49,255), shaft=(69,57,48,255), stock=(82,65,48,255),
                            rail=(133,112,79,255), bar=(159,136,101,255))
        offset = TOWER_SETBACK
        scale = (self.d/2-offset)/base

        def radial(role, mesh, **tags):
            mesh.apply_scale((1, 1, scale))
            mesh.apply_translation((0, 0, offset))
            self.mesh(role, mesh, **tags)

        # A side door reaches the floor through both the plinth and the shaft.
        door = math.asin(.55/(base-.43))
        n = 4*math.ceil(math.tau*base/(4*.55))
        angles = sorted({door, math.tau-door, *(math.tau*i/n for i in range(n+1) if door < math.tau*i/n < math.tau-door)})
        for a, b in zip(angles, angles[1:]):
            radial('plinth', sector_mesh(0,0,base-.43,base,a,b,0,.28))
        start = len(self.placements)
        self.ring('brick', 0, 0, base-.04, .36, .28, curb,
                  top_radius=neck, gaps=((0,door,0,DOOR_TOP),
                  (math.pi,.11,curb*.57,curb*.57+.52)))
        for i in range(start,len(self.placements)):
            p = self.placements[i]
            self.placements[i] = replace(p, position=(p.position[0],p.position[1],p.position[2]*scale+offset),
                                         dimensions=(p.dimensions[0],p.dimensions[1],p.dimensions[2]*scale))
        jamb = (base-.04+(neck-base+.04)*(DOOR_TOP-.28)/(curb-.28))
        self.member('sill',jamb-.41,jamb+.02,DOOR_TOP,DOOR_TOP+.16,
                    offset-(jamb*math.sin(door)+.10)*scale,offset+(jamb*math.sin(door)+.10)*scale)

        # Polygonal bonnet: staggered rows of boards change slope at the shoulder.
        levels = [(curb, neck+.14), (axle+.34, neck+.09),
                  (axle+.86, neck*.78), (axle+1.30, neck*.39), (axle+1.43, .09)]
        boards = 4*math.ceil(math.tau*neck/(4*.38))
        for row, ((lo,r0),(hi,r1)) in enumerate(zip(levels,levels[1:])):
            for i in range(boards):
                a,b = (math.tau*(j+.5*(row%2))/boards for j in (i,i+1))
                radial('cap',sector_mesh(0,0,r0-.075,r0,a,b,lo,hi,r1-.075,r1,1))
        self.member('cap',-.10,.10,axle+1.36,axle+1.50,offset-.10*scale,offset+.10*scale)

        # The windshaft emerges from the cap; the lattice lives entirely in
        # front of it, even at the bottom of the descending stock.
        plane = -self.d/2+.19
        self.member('shaft',-.16,.16,axle-.16,axle+.16,plane-.19,offset-neck*scale+.23)
        for sail in range(4):
            def timber(role, a, b, l, r, depth, **tags):
                polygon = [(a,l),(b,l),(b,r),(a,r)]
                for _ in range(sail):
                    polygon = [(-v,u) for u,v in polygon]
                self.mesh(role, oriented_profile([(u,axle+v) for u,v in polygon],
                                                  depth,'x',0,plane+(.09 if sail%2 else -.09)), sail=sail, **tags)

            chord = min(.90,radius*.15)*self.vary('sail-chord', .11)
            if sail < 2:
                timber('stock',-radius,radius,-.085,.085,.18)
            for fraction in (.49,1):
                at = chord*fraction
                timber('rail',first,radius-.035,at-.035,at+.035,.072)
            for i in range(bays+1):
                at = first+(radius-first-.08)*i/bays
                timber('bar',at,at+.055,.03,chord+.035,.075,bay=i)
        return self.document({'sail_radius': radius, 'axle_height': axle, 'sail_bays': bays})


def substances_for(form):
    return {DEFAULT_SUBSTANCE, *SUBSTANCES.values()}


def build_document(request):
    return PolderMill(request).compose()


def random_controls(product, rng):
    return roll(FORMS[product], rng)


def rule_checks(document, form):
    _, _, base, _, _, _, bays = PolderMill(document.request).layout()
    rotor = [p for p in document.placements if p.role in ('stock','rail','bar')]
    found = Counter((p.role,p.parameters.get('sail'),p.parameters.get('bay')) for p in rotor)
    expected = Counter({('rail',s,None): 2 for s in range(4)})
    expected.update(('stock',s,None) for s in range(2))
    expected.update(('bar',s,i) for s in range(4) for i in range(bays+1))
    yield ('sail_frames', found == expected, 'Two crossing stocks carry four complete lattices.',
           'A sail stock, rail, or bar is missing or duplicated.', [p.id for p in rotor])
    # Test the central clear rectangle, avoiding diagonal jamb corners.
    blocked = [p.id for p in document.placements if all(
        abs(v-c) < h+w/2-1e-6 for v,c,h,w in zip(p.position,(base-.33,1,TOWER_SETBACK),(.47,.91,.30),p.dimensions))]
    yield ('mill_door', not blocked, 'The side doorway is open through the plinth and tower.',
           'The side doorway is obstructed.', blocked)
