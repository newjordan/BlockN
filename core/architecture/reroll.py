"""Seeded controls for the catalog outside the historic Composer registry.

Dimensions are drawn in construction order. Never independently stretch three
axes of a default building: treads determine run, bays determine frontage,
and the chosen roof or street plan constrains its own envelope.
"""
import math
import random

import numpy as np

from . import baywork, builtin, cathedral, classical_forms, marble_run, persian, settlement, timberwright, victorian
from .schema import BuildRequest


def _module(name, variant, rng):
    def between(a, b):
        return round(rng.uniform(a, b), 2)

    if name == 'stair':
        steps = rng.randint(6, 23)
        return dict(width=between(1.5, 3.8), height=round(steps * between(.14, .18), 2),
                    depth=round(steps * between(.26, .37), 2), parameters={'steps': steps})
    if name == 'ramp':
        run = between(4, 15)
        return dict(width=between(1.6, 3.6), depth=run, height=round(run * between(.08, .19), 2))
    if name == 'column':
        diameter = between(.48, 1.12)
        return dict(width=diameter, depth=diameter, height=round(diameter * between(4.8, 7.6), 2))
    if name in ('arcade', 'facade'):
        count = rng.randint(3, 8)
        openings = 'arch' if name == 'arcade' else rng.choice(('mixed', 'window', 'door', 'arch'))
        if variant in baywork.ORDERS:
            # Leave bays unset so the period mason can redivide the rhythm
            # if the glazier needs wider jambs or the player needs clearance.
            pitch = baywork.ORDERS[variant].pitch
            return dict(width=round(count * pitch * between(.94, 1.06), 2), height=between(4.8, 7.2),
                        depth=between(.42, 1.15), openings=openings,
                        parameters={'rhythm': rng.choice(baywork.RHYTHMS[1:]), 'variation': between(.4, 1.)})
        pitch = between(2.6, 3.55)
        # Openings take 56% of the bay. Keep a full wall thickness in
        # each outer jamb after rounding the pitch to centimetres.
        return dict(bays=count, width=round(count * pitch, 2), height=between(4., 6.2),
                    depth=between(.38, min(.69, .215 * pitch)) if name == 'facade' else between(.72, 1.28),
                    openings=openings)
    if name == 'structural-grid':
        nx, nz, levels = rng.randint(2, 6), rng.randint(2, 5), rng.randint(1, 4)
        return dict(width=round(nx * between(3.2, 5.), 2), depth=round(nz * between(3.2, 5.), 2),
                    height=round(levels * between(3.2, 4.4), 2), levels=levels, bays=nx,
                    parameters={'bays_z': nz})
    if name == 'spire-cluster':
        n = rng.randint(2, 5)
        return dict(width=between(14, 21), depth=between(13, 19), height=between(10, 19), bays=n)
    if name == 'roof':
        w, d = between(5., 13.), between(5., 11.)
        if variant == 'dome':
            d = w
        h = between(.32, .64) if variant == 'flat' else round(min(w, d) * between(.25, .48), 2)
        return dict(width=w, height=h, depth=d)
    spans = {
        'wall': ((5.8, 13.), (3.2, 4.9), (.24, .64)),
        'slab': ((3., 14.), (.21, .62), (3., 11.)),
        'beam': ((3., 10.), (.32, .68), (.21, .54)),
        'site-pad': ((9., 22.), (.42, 1.26), (7., 17.)),
        'room-shell': ((6.5, 13.), (3.3, 5.), (6., 12.)),
        'platform': ((4., 8.), (1.4, 4.), (3., 7.)),
        'bridge': ((6., 14.), (1.5, 4.), (1.6, 3.)),
    }
    controls = {k: between(*span) for k, span in zip(('width', 'height', 'depth'), spans[name])}
    if name in ('room-shell', 'wall'):
        controls['openings'] = rng.choice(('door', 'mixed', 'arch', 'window'))
    if name in ('bridge', 'platform'):
        controls['parameters'] = {'deck_thickness': between(.21, .36)}
    return controls


def _classical(name, rng):
    """Budget column clearance before laying anything, even for the widest capital."""
    _, dimensions, _ = classical_forms.FORMS[name]
    w, h, d = (round(size * rng.uniform(.8, 1.25)) for size in dimensions)
    if name == 'classical-rotunda':
        d = w
    if name in classical_forms.MASONRY_FORMS:
        bays = rng.choice((2, 3)) if name == 'classical-triumphal-arch' else rng.randint(4, 10)
    else:
        # A court needs the short row to fit too. A rotunda's limiting
        # dimension is a chord, not its circumference divided by the count.
        span, rise = {
            'classical-portico': (.86 * w, .70 * h), 'classical-stoa': (.86 * w, .70 * h),
            'classical-basilica': (.70 * d, .60 * h), 'classical-rotunda': (w, .56 * h),
        }.get(name, (.68 * min(w, d), .64 * h))
        clearance = max(1.3 * rise * order.capital_width_ratio /
                        (order.shaft_height_ratio + order.base_height_ratio + order.capital_height_ratio)
                        for order in classical_forms.ORDER_SPECS.values())
        def fits(n):
            if name == 'classical-rotunda':
                return .72 * w * math.sin(math.pi / max(8, 2 * n)) > clearance
            return span / n > clearance
        bays = rng.choice([n for n in range(2, 13) if fits(n)])
    return dict(width=w, height=h, depth=d, bays=bays,
                levels=rng.randint(1, 3) if name == 'classical-aqueduct' else None)


def _temple(rng):
    front = rng.choice((4, 6, 8, 10))
    side = front + rng.choice((2, 4, 6))
    pitch = rng.uniform(2.1, 2.8)
    return dict(width=round(front * pitch), depth=round(side * pitch), height=round(pitch * rng.uniform(3, 5)),
                parameters=dict(front_columns=front, side_columns=side, preset=rng.choice(('compact', 'canonical', 'monumental')),
                                pediment_slope=round(rng.uniform(.8, 1.3), 2),
                                entablature_depth=round(rng.uniform(.83, 1.2), 2),
                                side_roof_overhang=round(rng.uniform(.85, 1.3), 2),
                                foundation_apron=rng.choice((True, False)), arch_portal=rng.random() < .33,
                                dome_cap=rng.random() < .22))


def sample(product, seed, variant, detail):
    from .service import describe_product

    spec = describe_product(product)
    name = spec['name']
    options = [v for v in spec['variants'] if v not in ('auto', 'random')] or ['auto']
    if variant not in (None, 'auto', 'random', *options):
        raise ValueError(f"{name} variant must be one of {', '.join(options)}")
    # Separate streams keep a pinned choice from moving the dimensions.
    def draw(key):
        return random.Random(f'{name}:{seed}:{key}')

    chosen = variant if variant in options else draw('variant').choice(options)
    rng = draw('controls')
    style = 'classical'
    if name in classical_forms.FORMS:
        controls = _classical(name, rng)
    elif name == 'classical-building':
        controls = _temple(rng)
    elif name == cathedral.PRODUCT:
        style = 'gothic'
        controls = cathedral.random_controls(rng)
        controls['parameters'] = dict(choir_bays=rng.randint(2, 4), apse_sides=rng.choice((5, 7, 9)))
        if chosen != 'early-english':
            controls['parameters']['spire_ratio'] = round(rng.uniform(.24, .35), 2)
    elif name == marble_run.PRODUCT:
        controls = marble_run.random_controls(np.random.RandomState(rng.getrandbits(32)))
    elif name in (timberwright.PRODUCT, victorian.PRODUCT):
        module, style = (timberwright, 'timber') if name == timberwright.PRODUCT else (victorian, 'victorian')
        controls = module.random_controls(rng, variant=chosen)
        controls['parameters'] = dict(finish=draw('finish').choice(tuple(module.FINISHES)))
        if module is timberwright:
            controls['parameters'].update(porch=rng.random() < .70, chimney=rng.random() < .85)
    elif name == persian.PRODUCT:
        style = 'persian'
        width = rng.randint(26, 46)
        controls = dict(width=width, depth=round(width * rng.uniform(1.08, 1.45)),
                        height=round(width * rng.uniform(.34, .46)),
                        parameters=dict(finish=draw('finish').choice(tuple(persian.FINISHES))))
    elif name in settlement.PRODUCT_NAMES:
        style = 'contemporary'
        controls = settlement.random_controls(name, variant=chosen, rng=rng)
        controls.pop('height')  # settlements set the height of each building independently
        if name == settlement.ENGLISH:
            controls['parameters'] = dict(manor=rng.choice((True, False)))
    else:
        # Don't dress a solid masonry pier, radial arch or ramp as a
        # single oak block. Timber is drawn only for compatible sections.
        wood = name in ('slab', 'beam', 'roof', 'site-pad', 'wall', 'room-shell')
        style = draw('style').choice([s for s in builtin.PALETTES if wood or s != 'timber'])
        controls = _module(name, chosen, rng)
    controls['variant'] = chosen
    controls['detail'] = detail or controls.get('detail') or draw('detail').choice(('concept', 'standard'))
    return BuildRequest(product=name, seed=seed, architect=spec['architect_id'], style=style, **controls)
