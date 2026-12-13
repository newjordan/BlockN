"""Compare real builds, not just seeds. Keep only measurements between candidates."""
from __future__ import annotations

from collections import Counter
import hashlib
import math

import numpy as np

from . import agent
from .compiler import ArchitectureCompileError
from .historic import roll_request
from .service import build, describe_product


def _measure(result):
    """Ignore names, colour, seed and placement order when detecting repeats."""
    hashes = []
    for block in result.scene.blocks:
        # Compare actual world-space vertices, including separately cut wedges
        # that occupy the same axis-aligned box. Quantise to 0.1 mm.
        vertices = np.rint(block.mesh.vertices * 10000).astype('<i8')
        # A different vertex numbering is not a different stone. Preserve
        # the grouping by member, even where adjacent stones share a bed.
        order = np.lexsort(vertices.T)
        hashes.append(hashlib.sha256(vertices[order].tobytes()).digest())
    parts = result.document.placements
    return dict(geometry=hashlib.sha256(b''.join(sorted(hashes))).hexdigest(),
                bounds=list(result.quality.metrics['bounds_size']), members=len(parts),
                unresolved_bearings=result.physical.unresolved_bearing_count,
                peak_utilisation=round(result.physical.max_utilisation, 6),
                roles=dict(sorted(Counter(p.role for p in parts).items())))


def _distance(a, b):
    """Contrast proportions and trade mix, not surface colour or raw complexity."""
    x, y, z = a['bounds']
    w, h, d = b['bounds']
    shape = abs(math.log((x/z) / (w/d))) + abs(math.log((y/x) / (h/w)))
    mix = sum(abs(a['roles'].get(k, 0)/a['members'] - b['roles'].get(k, 0)/b['members'])
              for k in sorted(a['roles'].keys() | b['roles'].keys()))
    return shape + mix + abs(math.log(a['members']/b['members'])) / 4


def _select(pool, count, budget):
    """Farthest-first; always reserve room for the cheapest remaining studies."""
    selected = []
    while len(selected) < count:
        more = count - len(selected) - 1
        options = []
        for row in pool:
            reserve = sorted(r['members'] for r in pool if r is not row)[:more]
            if len(reserve) == more and row['members'] + sum(reserve) <= budget:
                options.append(row)
        if not options:
            break
        # Start with the best measured bearing coverage. Subsequent studies
        # favour new orders, then contrast, then coverage to break ties.
        def score(row):
            return (all(row['variant'] != s['variant'] for s in selected),
                    min((_distance(row, s) for s in selected), default=0),
                    -row['unresolved_bearings']/row['members'], -row['peak_utilisation'])
        pick = max(options, key=score)
        selected.append(pick)
        pool.remove(pick)
        budget -= pick['members']
    return selected


def explore(product, count=1, seed=0, *, candidates=None, variant=None, detail='concept', parameters=None,
            max_members=agent.MAX_PLACEMENTS):
    """Screen successive rolls into a replayable agent recipe and an audit trail.

    A shortlist is all-or-nothing. Inputs are never relaxed to fill an order.
    The normal roll path remains cheap and never silently advances a seed.
    """
    agent._integer(count, 'count', 1, agent.MAX_BUILDINGS)
    candidates = 2 * count if candidates is None else candidates
    agent._integer(candidates, 'candidates', count, 64)
    agent._integer(max_members, 'max_members', 1, agent.MAX_PLACEMENTS)
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError('seed must be an integer')
    if parameters is not None and not isinstance(parameters, dict):
        raise ValueError('parameters must be an object')
    name = describe_product(product)['name']
    rows, pool, seen = [], [], set()
    for key in range(seed, seed + candidates):
        request = roll_request(name, key, variant=variant, detail=detail)
        request.parameters.update(parameters or {})
        row = dict(seed=key, variant=request.variant, request=request.to_dict())
        rows.append(row)
        try:
            result = build(agent._request(row['request']))
        except (ValueError, ArchitectureCompileError) as exc:
            row['rejected'] = str(exc)
            continue
        row['quality'] = result.quality.status
        if result.quality.status != 'pass':
            row['rejected'] = ', '.join(c.code for c in result.quality.checks if c.status != 'pass')
        elif len(result.document.placements) > max_members:
            row['rejected'] = f'{len(result.document.placements)} members exceeds {max_members}'
        else:
            row.update(_measure(result))
            if row['geometry'] in seen:
                row['rejected'] = 'duplicate geometry'
            else:
                seen.add(row['geometry'])
                pool.append(row)
        del result
    chosen = _select(pool, count, max_members)
    if len(chosen) < count:
        reasons = Counter(r['rejected'] for r in rows if 'rejected' in r)
        reason = '; '.join(f'{n} × {why}' for why, n in reasons.most_common(3)) or 'combined member budget'
        raise agent.BatchQualityError(f'{name}: cannot select {count} distinct passing builds from {candidates} '
                                      f'within {max_members} members: {reason}')
    recipe = {'schema_version': agent.SCHEMA, 'buildings': [
        {'id': f'study-{i:03d}', 'request': row['request']} for i, row in enumerate(chosen, 1)]}
    return dict(recipe=recipe, candidates=rows, selected=[r['seed'] for r in chosen],
                members=sum(r['members'] for r in chosen))
