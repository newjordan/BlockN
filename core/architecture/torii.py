"""Timber Myōjin torii: inward-raking posts, through tie and upswept cap."""
import math
import sys

import trimesh

from .historic import Composer, hull, number, oriented_profile
from .schema import ArchitectInfo
from .sonnet import form, verse

ARCHITECT = ArchitectInfo('torii', '1.0.0', 'Japanese Myōjin Torii Architect')
PRODUCT = STYLE = 'japanese-myojin-torii'
SIZE = dict(width=(3.2, 7.5), height=(3.1, 6.), depth=(.58, 1.05))
VARIANTS = ('vermilion-and-charcoal', 'natural-hinoki')
PROFILES = ('gentle-sweep', 'deep-sweep')
KINDS = dict(plinth='foundation', post='column', tie='beam', wedge='beam',
             tablet='wall', seat='beam', shimaki='beam', kasagi='beam')
FORMS = {PRODUCT: form(PRODUCT, 'Myōjin shrine gateway with round raking posts and a double curved lintel.',
                       (5.4, 4.5, .76), VARIANTS, KINDS, size=SIZE,
                       lines={'cap-sweep': PROFILES}, reroll_precision=dict.fromkeys(SIZE, 2))}
DEFAULT_SUBSTANCE = 'cedar'
SUBSTANCES = {'plinth': 'granite'}


def pierced_post(foot, crown, radius, head, sill):
    """Loft the shaft around a rectangular through-mortise along X."""
    vertices, faces = [], []
    for y in (.18, sill, sill+.21, head):
        t = (y-.18)/(head-.18)
        r = radius*(1-.13*t)
        x = foot+(crown-foot)*t
        # Register both mouths at the same cheek planes even as the post tapers.
        a = math.asin(.085/r)
        stops = [(0,0), (3,a), (13,math.pi-a), (19,math.pi+a),
                 (29,math.tau-a), (32,math.tau)]
        for (i,u),(j,v) in zip(stops, stops[1:]):
            for k in range(j-i):
                angle = u+(v-u)*k/(j-i)
                vertices.append((x+r*math.cos(angle), y, r*math.sin(angle)))

    def fan(loop):
        faces.extend((loop[0], b, c) for b,c in zip(loop[1:], loop[2:]))

    fan(list(range(32)))
    fan(list(range(96,128)))
    for base in (0,32,64):
        for i in range(32):
            if base == 32 and not (3 <= i < 13 or 19 <= i < 29):
                continue
            b, c = base+i, base+(i+1)%32
            fan([b,c,c+32,b+32])
    for base in (32,64):
        fan([base+i%32 for i in (*range(13,20), *range(29,36))])
    for i,j in ((3,13),(19,29)):
        fan([32+i,32+j,64+j,64+i])
    mesh = trimesh.Trimesh(vertices, faces, process=False)
    mesh.fix_normals()
    return mesh


class Torii(Composer):
    module = sys.modules[__name__]
    SIZE = (.58, 7.5)

    def compose(self):
        for key, value in zip(SIZE, (self.w, self.h, self.d)):
            number(value, key, *SIZE[key])
        red = self.variant == VARIANTS[0]
        timber = (183, 53, 32, 255) if red else (171, 125, 78, 255)
        self.PALETTE = dict.fromkeys(KINDS, timber)
        self.PALETTE.update(kasagi=(39, 37, 35, 255) if red else (117, 78, 48, 255),
                            plinth=(104, 104, 101, 255), tablet=(96, 62, 37, 255),
                            wedge=(116, 64, 37, 255))
        half = self.w/2
        sweep = (.018 if verse(self.request)['cap-sweep'] == PROFILES[0] else .039)
        rise = self.w*sweep*self.vary('eave-rise', .12)
        top = self.h-rise
        foot_x = min(half*.70, half-self.d/2)
        rake = self.h*.031*self.vary('post-rake', .14)
        radius = min(.255, self.d*.315, self.w*.047)
        plinth_h = .18
        shoulder = top-.26
        tie_y = max(2.08, shoulder-min(.72, self.h*.19))

        def ring(x, y, r):
            return [(x+r*math.cos(i*math.tau/32), y, r*math.sin(i*math.tau/32))
                    for i in range(32)]

        # Both lintels and the saddles use identical stations along the sweep.
        grid = [half*i/16 for i in range(-15,16)]
        def soffit(u):
            return shoulder+rise*(abs(u)/half)**3

        for side in (-1, 1):
            x = side*foot_x
            self.mesh('plinth', hull(ring(x, 0, self.d/2)+ring(x, plinth_h, self.d*.44)), side=side)
            crown = side*(foot_x-rake)
            lo, hi = crown-radius, crown+radius
            grid.extend([lo, hi])
            head = min(soffit(lo), soffit(hi))-.075
            self.mesh('post', pierced_post(x, crown, radius, head, tie_y), side=side)
            stations = sorted(u for u in grid if lo <= u <= hi)
            saddle = [(lo,head),(hi,head)] + [(u,soffit(u)) for u in reversed(stations)]
            self.mesh('seat', oriented_profile(saddle, 2*radius, 'x', 0, 0), side=side)
            # Drive the packing key above the nuki, nose towards the opening.
            y = tie_y+.16
            key = [(side*u, y+v) for u,v in ((abs(crown)-radius-.1,0),
                   (foot_x+radius+.09,0),(foot_x+radius+.09,.05),
                   (abs(crown)-radius,.05),(abs(crown)-radius-.1,.018))]
            self.mesh('wedge', oriented_profile(key, .17, 'x', 0, 0), side=side)
        end = foot_x+radius+.16
        self.member('tie', -end, end, tie_y, tie_y+.16, -.085, .085)
        self.member('tablet', -.16, .16, tie_y+.16, shoulder, -.055, .055)

        def lintel(role, span, lower, upper, depth):
            xs = sorted(set(grid + [-span, span]))
            def line(u, level):
                return (u, top+level+rise*(abs(u)/half)**3)
            polygon = [line(u, lower) for u in xs] + [line(u, upper) for u in reversed(xs)]
            self.mesh(role, oriented_profile(polygon, depth, 'x', 0, 0))

        grid.extend([-.94*half, .94*half])
        lintel('shimaki', .94*half, -.26, -.11, .29)
        lintel('kasagi', half, -.11, 0, min(.45, self.d*.66))
        return self.document(dict(post_rake=rake, eave_rise=rise, tie_soffit=tie_y))


def build_document(request):
    return Torii(request).compose()


def random_controls(product, rng):
    return {key: rng.uniform(*span) for key, span in SIZE.items()}


def substances_for(form):
    return {'cedar', 'granite'}


def rule_checks(document, form):
    def geometry(p):
        return (p.role, p.position, p.dimensions, p.block_type,
                p.parameters.get('vertices'), p.parameters.get('faces'))

    expected = {p.id: geometry(p) for p in build_document(document.request).placements}
    actual = {p.id: geometry(p) for p in document.placements}
    changed = sorted(key for key in expected.keys() | actual.keys() if expected.get(key) != actual.get(key))
    ok = not changed and len(actual) == len(document.placements)
    yield ('gateway_joinery', ok, 'Raking posts, tie and curved lintels fit the open gateway.',
           'A gateway member is missing, displaced, duplicated or altered.', changed)
