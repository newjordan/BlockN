"""The Orrery Citadel: a castle planned around a monumental sky instrument.

The meridian sets out both trunnion towers, the raised arcade between them,
and the clearance of their lanterns. The outer court inherits the Norman
vault, stone-cutting and joinery; only the celestial order is imaginary.
"""
import math
import sys

from . import castle, castleworks, skywheel
from .grammar import Bounds, TOL
from .historic import Form, Voids, TAU, number, oriented_profile
from .schema import ArchitectInfo

ARCHITECT = ArchitectInfo('fantasy', '1.0.0', 'Celestial Castle Architect')
STYLE = 'fantasy'
PRODUCT = 'orrery-citadel'
RAYS = (8, 10, 12, 14, 16)
SIZES = {'width': (30, 44), 'height': (32, 52), 'depth': (20, 36)}
FORMS = {PRODUCT: Form(
    PRODUCT, 'Six lantern towers and a vaulted court around a jewel-cut sky wheel',
    (36, 40, 24), ('sunwheel', 'twin-moons'),
    frozenset({'gate_tower', 'gate_arch', 'chamber_board', 'arcade', 'bridge_arch', 'sky_rim',
               'bearing', 'saddle', 'jewel', 'ray', 'tower', 'lantern', 'spire', 'finial'}),
    {'levels': 3}, ('rays', 'phase'),
    {**SIZES, 'height_to_width': [.94, 1.42], 'depth_to_width': [.56, .95],
     'levels': [2, 4], 'rays': RAYS, 'phase': [-180, 180],
     'phase_unit': 'degrees, snapped to a rim joint interval',
     'system': 'original fantasy architecture, not a historical reconstruction'})}
KINDS = dict(castle.KINDS, **skywheel.KINDS, arcade='wall', bridge_arch='arch', tower='wall',
             pier_band='entablature', lantern='column', spire='roof', seam='beam', finial='ornament',
             coping='entablature', eave='entablature', gonfalon='ornament',
             silk='ornament', tassel='ornament', crown='entablature')
SUBSTANCES = dict(castle.SUBSTANCES, **skywheel.SUBSTANCES, bridge_arch='sandstone',
                  spire='slate', seam='bell-bronze', finial='bell-bronze',
                  pier_band='sandstone', eave='sandstone', gonfalon='painted-linen',
                  silk='painted-linen', tassel='bell-bronze', crown='bell-bronze')


def palette(lunar):
    stone = (173, 192, 206, 255) if lunar else (225, 204, 168, 255)
    trim = (231, 232, 218, 255) if lunar else (253, 226, 178, 255)
    gilt = (238, 178, 82, 255)
    blue = (41, 57, 109, 255) if lunar else (22, 101, 109, 255)
    accent = (93, 120, 150, 255) if lunar else (176, 111, 75, 255)
    return dict(castle.PALETTE, wall=stone, tower=stone, arcade=stone, plinth=accent,
                light=(36, 83, 105, 255), lantern=trim, arch=trim, coping=trim,
                eave=trim, pier_band=accent, bridge_arch=accent, pier=trim, spire=blue, seam=gilt,
                crown=gilt, silk=gilt, tassel=gilt, haunch=accent,
                gonfalon=(29, 101, 150, 255) if lunar else (151, 33, 52, 255),
                sky_rim=blue, orbit=gilt, ray=gilt, fillet=gilt, finial=gilt, bearing=gilt, index=gilt,
                jewel=(85, 203, 207, 255) if lunar else (201, 59, 42, 255), ember=(255, 186, 56, 255))


class Citadel(castle.Castle):
    module = sys.modules[__name__]

    def compose(self):
        for key, size in zip(SIZES, (self.w, self.h, self.d)):
            number(size, key, *SIZES[key])
        self.ratio(self.h / self.w, 'height/width', .94, 1.42)
        self.ratio(self.d / self.w, 'depth/width', .56, .95)
        levels = self.control('levels', 2, 4)
        params = self.request.parameters
        rays = params.get('rays', self.pick('rays', (12, 10, 14, 16, 8)))
        if not isinstance(rays, int) or rays not in RAYS:
            raise ValueError(f'rays must be one of {RAYS}')
        phase = number(params.get('phase', self.pick('phase', (0, 20, -20, 35, -35))), 'phase', -180, 180)
        self.lunar = self.variant == 'twin-moons'
        self.PALETTE = palette(self.lunar)
        # Coarse body work leaves the fine module to the instrument, the
        # tracery and the lanterns, as in the outer ward of a Norman castle.
        self.grade = 'standard' if self.detail == 'presentation' else 'concept'
        radius = .251 * self.w * self.vary('meridian', .04)
        pivot = .315 * self.h * self.vary('rise', .04) + radius
        half_span, side = .305 * self.w, .15 * self.w
        bays = 2 * math.ceil(half_span / 3.78 - .5) + 1
        self.bridge(half_span, pivot - radius - .46, bays)
        instrument = skywheel.build(self, pivot, radius, half_span - radius, rays, math.radians(phase))
        for sign in (-1, 1):
            self.tower(sign * (half_span + side / 2), 0, side, pivot + 1.12, self.h,
                       .111 * self.w, levels, primary=True)
        self.court()
        return self.document(dict(typology='celestial instrument court', meridian=instrument,
                                  arcade_bays=bays, tower_levels=levels, lanterns=6))

    def bridge(self, half, deck, bays):
        # The same odd subdivision sets out piers, vaults and their imposts.
        pitch = 2 * half / bays
        clear = pitch * .33
        spring = deck - clear - 1.22
        voids = Voids(0)
        for k in range(bays):
            x = (k - (bays - 1) / 2) * pitch
            voids.arch(x, clear, 0, spring, .35, f'bridge.{k}', 'bridge_arch')
        self.run('arcade', 'x', 0, 0, 2 * half, 0, deck - .32, 1.12, voids)
        self.ashlar('coping', (0, deck - .16, 0), (2 * half, .32, 1.48))
        for i in range(bays + 1):
            x = -half + i * pitch
            w = (pitch - 2 * clear) * (.5 if i in (0, bays) else 1.)
            if not i:
                x += w / 2
            elif i == bays:
                x -= w / 2
            for sign in (-1, 1):
                self.ashlar('pilaster', (x, spring / 2, sign * .69), (.58 * w, spring - .6, .26))
                for y in (.15, spring - .15):
                    self.add('pier_band', (x, y, sign * .74), (w, .3, .36), construction='pier collar')

    def court(self):
        # The main gate and the central bridge opening share one clear axis.
        eave = .082 * self.w
        x, z = self.w / 2 - eave, self.d / 2 - eave
        side = .111 * self.w
        front, width = -self.d / 2 + .38, 6.2
        self.gate_tower(0, front, width, 5., 0, 8.42 * self.vary('gate', .06), 1.2)
        height = 5.15 * self.vary('court', .08)
        for sign in (-1, 1):
            self.screen('x', sign * width / 2, sign * (x - side / 2), -z, height)
            for end in (-1, 1):
                tip = self.h * (.435 if end < 0 else .55) * self.vary(f'turret.{end}', .06)
                self.tower(sign * x, end * z, side, .594 * tip, tip, eave, 1 if end < 0 else 2)
                self.screen('z', end * .075 * self.w, end * (z - side / 2), sign * x, height)
        self.screen('x', -x + side / 2, x - side / 2, z, height, gallery=True)

    def screen(self, axis, a, b, cross, height, gallery=False):
        length, mid = abs(b - a), (a + b) / 2
        voids = Voids(0)
        # Leave a sheltered open loggia along the far edge of the court.
        if gallery:
            n = math.ceil(length / 3.7)
            pitch = length / n
            for i in range(n):
                voids.arch((i - (n - 1) / 2) * pitch, .29 * pitch, .6, height - 1.74,
                           .25, f'loggia.{i}', 'window_arch')
        self.run('curtain_wall', axis, mid, cross, length, 0, height, .92, voids)
        self.run('coping', axis, mid, cross, length, height, height + .27, 1.14)
        if not gallery:
            # A blind arcading band on the outside of the curtain. Mark
            # alternate bays by the short banners of the celestial house.
            sign = -1 if cross < 0 else 1
            n = max(2, math.ceil(length / 2.5))
            pitch = length / n
            spring = height - pitch / 2
            for i in range(n):
                at = min(a, b) + (i + .5) * pitch
                self.arch_head('coping', axis, at, cross + sign * .56, .2, pitch / 2 - .21,
                               spring, .21, voussoir_role='bridge_arch')
                if axis == 'x' and (i if mid > 0 else n - 1 - i) % 2 == 0:
                    self.pennant(at, cross - .46, spring, .55 * pitch, spring - .82)
            for i in range(n + 1):
                u = min(a, b) + i * pitch
                self.lathe('pilaster', u if axis == 'x' else cross + sign * .58,
                           cross + sign * .58 if axis == 'x' else u, [(0, .12), (spring, .12)], sides=8)
        self.crenellate('merlon', axis, min(a, b), max(a, b), cross, height + .27, .84, .98, .64, .81)

    def pennant(self, x, z, top, width, length):
        self.add('tassel', (x, top - .05, z - .085), (width + .22, .1, .17), construction='banner rail')
        h, y = width / 2, top - .1
        shape = [(-h, y), (h, y), (h, y - length + h), (0, y - length), (-h, y - length + h)]
        self.mesh('gonfalon', oriented_profile(shape, .035, 'x', x, z - .09), construction='silk pennant')
        for sign in (-1, 1):
            self.add('silk', (x + sign * h * .86, y - (length - h) / 2, z - .115),
                     (.05, length - h, .015), construction='woven trim')
        star = [(math.sin(i * TAU / 16) * h * (.69 if not i % 2 else .29),
                 y - .45 * length + math.cos(i * TAU / 16) * h * (1.22 if not i % 2 else .4))
                for i in range(16)]
        self.mesh('silk', oriented_profile(star, .015, 'x', x, z - .115), construction='eight-point device')

    def tower(self, x, z, side, neck, tip, flare, levels, primary=False):
        start = len(self.placements)
        h = side / 2
        foot = 1.06
        self.shell('plinth', -h, h, -h, h, 0, foot, self.T)
        self.core(-h + self.T, h - self.T, 0, foot, -h + self.T, h - self.T)
        base = 5.9 if primary else min(.49 * neck, 5.8)
        pitch = (neck - base - .58) / levels
        for axis, length in (('x', side), ('z', side - 2 * self.T)):
            for sign in (-1, 1):
                voids = Voids(foot)
                # The inner walls of the great towers carry the bronze bearings.
                if axis == 'x' or (primary and x * sign > 0):
                    for i in range(levels):
                        sill = base + (i + .12) * pitch
                        spring = sill + min(2.9, pitch * .82 - .67)
                        pair = primary and axis == 'x'
                        for j, at in enumerate((-.68, .68) if pair else (0.,)):
                            voids.arch(at, .38, sill, spring, .21, f'tower.{axis}.{sign}.{i}.{j}', 'window_arch')
                self.run('tower', axis, 0, sign * (h - self.T / 2), length, foot, neck, self.T, voids)
                castleworks.dress_lights(self, voids, axis, 0, sign * h, sign)
        # Stone ribs stand proud of the shaft, broken by string courses.
        for sign in (-1, 1):
            for end in (-1, 1):
                self.ashlar('pilaster', (sign * (h - .23), neck / 2, end * (h + .135)), (.46, neck, .27))
            for i in range(levels):
                self.run('pier_band', 'x', 0, sign * (h + .105), side - .92,
                         base + pitch * i - .22, base + pitch * i, .21)
        # A solid oversailing platform catches the diagonal lantern columns.
        self.ashlar('eave', (0, neck + .18, 0), (side + .36, .36, side + .36))
        if z < 0:
            self.pennant(0, -h, base - .37, side * .38, base - 1.1)
        self.lantern(neck + .36, tip, flare, primary)
        self.shift(start, x, z)

    def lantern(self, low, tip, radius, primary):
        # Twelve hips, each a chain of cut rafters at the breaks of the profile.
        n = 12 if primary else 8
        top = low + (2.55 if primary else 1.36)
        track = radius * .61
        for i in range(n):
            a = TAU * i / n
            x, z = track * math.cos(a), track * math.sin(a)
            self.lathe('lantern', x, z, [(low, .27), (low + .2, .17), (top - .2, .16), (top, .27)],
                       sides=8, course=.73)
        self.ring('eave', 0, 0, track + .31, .62, top, top + .32)
        # A pendant star hangs from the octagonal or dodecagonal crown.
        self.ring('crown', 0, 0, track + .41, .1, top + .1, top + .2)
        self.add('seam', (0, top + .14, 0), (track * 2 - .5, .12, .12), construction='crossbar')
        mid = (low + top) / 2
        r = (top - low) * .29
        self.add('seam', (0, (mid + r + top + .08) / 2, 0), (.068, top + .08 - mid - r, .068),
                 construction='pendant rod')
        self.drum('ember', 0, 0, mid - r, mid, .03, .12, sides=8, construction='star pendant')
        self.drum('ember', 0, 0, mid, mid + r, .12, .03, sides=8, construction='star pendant')
        # Set outrigger beams on the bearing ring, under the feet of the hips.
        y = top + .32 + .38
        for i in range(n):
            a = TAU * i / n
            ends = [(r * math.cos(a), y - .19, r * math.sin(a)) for r in (track - .25, radius)]
            self.mesh('roof_rafter', castle.stick(*ends, .16, .19), construction='oak outrigger')
        end = tip - (1.92 if primary else 1.22)
        sweep = self.vary('sweep', .1)
        if self.lunar:
            profile = [(0, 1), (.13, .64), (.36, .77 * sweep), (.55, .64), (.77, .28), (1, .053)]
        else:
            profile = [(0, 1), (.1, .76), (.25, .55 * sweep), (.56, .34), (.78, .17), (1, .053)]
        rings = []
        for lift, reach in profile:
            rings.append([(radius * reach * math.cos(i * TAU / n), y + lift * (end - y),
                           radius * reach * math.sin(i * TAU / n)) for i in range(n)])
        for j, (lower, upper) in enumerate(zip(rings, rings[1:])):
            for i in range(n):
                face = [lower[i - 1], lower[i], upper[i], upper[i - 1]]
                self.roof_plane('spire', face, course=.8 if self.detail == 'concept' else .55,
                                piece=1.46, construction='slate skirt', tier=j)
                self.mesh('roof_rafter', castle.stick(lower[i], upper[i], .11, .14, .05),
                          construction='hip rafter')
                self.mesh('seam', castle.stick(lower[i], upper[i], .074, .078, -.065),
                          construction='gilt roll seam')
        self.drum('finial', 0, 0, end, end + .3, radius * .053 + .065, .36, construction='orb foot')
        self.drum('finial', 0, 0, end + .3, end + .58, .36, .15, construction='orb head')
        self.drum('finial', 0, 0, end + .58, tip, .15, .012, construction='sky needle')


def build_document(request):
    return Citadel(request).compose()


def random_controls(product, rng):
    width = rng.randint(31, 43)
    return dict(width=width, height=round(width * rng.uniform(1.05, 1.2)),
                depth=round(width * rng.uniform(.66, .82)), levels=rng.randint(2, 4),
                parameters={'rays': rng.choice(RAYS), 'phase': rng.randrange(-90, 91, 5)})


def rule_checks(document, form):
    parts = document.placements
    yield from castleworks.checks(parts)
    variant = next((p.parameters['style'] for p in parts if p.role == 'gate_tower'), None)
    yield from skywheel.checks(parts, variant)
    needles = [p for p in parts if p.role == 'finial' and p.parameters.get('construction') == 'sky needle']
    height = document.request.height or form.defaults[1]
    ok = len(needles) == 6 and sum(abs(Bounds.of(p).high[1] - height) <= TOL for p in needles) == 2
    yield ('lantern_crowns', ok, 'Six lanterns rise to paired high needles.',
           'The lantern skyline is incomplete.', [] if ok else [p.id for p in needles])
