"""Catalog-wide replay and construction regressions, including the CLI and desktop."""
import json
import random
import subprocess
import sys

import pytest

from core.architecture import BuildRequest, build, explore, list_products, roll_request
from core.architecture.agent import BatchQualityError, build_recipe, series_recipe


def test_catalog_draws_and_pins():
    state = random.getstate()
    for spec in list_products():
        name = spec['name']
        assert spec['reroll']['seeded']
        dimensions = set()
        for seed in range(12):
            r = roll_request(name, seed)
            assert r == roll_request(name, seed)
            assert r == BuildRequest.from_dict(r.to_dict())
            assert r.architect == spec['architect_id']
            dimensions.add((r.width, r.height, r.depth, r.levels, r.bays))
            for key in ('width', 'height', 'depth', 'levels', 'bays'):
                band = spec.get('rules', {}).get(key)
                value = getattr(r, key)
                if value is not None and isinstance(band, list) and len(band) == 2:
                    assert band[0] <= value <= band[1], (name, seed, key, value, band)
        assert len(dimensions) > 1, name
        for variant in set(spec['variants']) - {'auto', 'random'}:
            pin = roll_request(name, 41, variant=variant, detail='presentation')
            assert (pin.variant, pin.detail) == (variant, 'presentation')
    assert random.getstate() == state


def test_construction_controls_and_series():
    products = ['stair', 'facade', 'classical-rotunda', 'timber-house', 'iwan-court',
                'victorian-terrace', 'rainbell-aqueduct', 'english-village']
    recipe = series_recipe(len(products), 8, products, detail='concept')
    for i, entry in enumerate(recipe['buildings']):
        assert entry['request'] == roll_request(products[i], 8+i, detail='concept').to_dict()
    assert roll_request('classical-temple', 0) == roll_request('classical-building', 0)
    for seed in range(30):
        stairs = roll_request('stair', seed)
        steps = stairs.parameters['steps']
        assert .14 - 1e-9 <= stairs.height / steps <= .18 + 1e-9
        assert .26 - 1e-9 <= stairs.depth / steps <= .37 + 1e-9
        rotunda = roll_request('classical-rotunda', seed)
        assert rotunda.width == rotunda.depth


@pytest.mark.parametrize('name,seed,variant', [('slab', 41, 'floor'), ('arcade', 41, 'roman'),
                                             ('timber-house', 43, 'twin-gable'), ('classical-building', 41, 'doric')])
def test_real_orders_pass(name, seed, variant):
    result = build(roll_request(name, seed, variant=variant, detail='concept'))
    assert result.quality.status == 'pass', [c for c in result.quality.checks if c.status != 'pass']
    if name == 'slab':
        parts = result.document.placements
        assert all(p.parameters['unit'] == 'board' for p in parts)
        r = result.document.request
        assert sum(b.mesh.volume for b in result.scene.blocks) == pytest.approx(r.width*r.height*r.depth)


def test_explore_cli_replay_and_budget(tmp_path):
    log = tmp_path / 'audit.json'
    run = subprocess.run([sys.executable, '-m', 'blockn', 'explore', 'stair', '--seed', '9', '--count', '3',
                          '--candidates', '6', '--report', str(log)], text=True, capture_output=True, check=True)
    report = json.loads(log.read_text())
    assert not run.stderr
    assert json.loads(run.stdout) == report['recipe']
    assert report == explore('stair', 3, 9, candidates=6)
    chosen = [c for c in report['candidates'] if c['seed'] in report['selected']]
    assert len({c['geometry'] for c in chosen}) == 3
    assert all(c['quality'] == 'pass' for c in chosen)
    results, series = build_recipe(report['recipe'])
    assert series.quality.status == 'pass'
    assert sum(len(r.document.placements) for _, r in results) == report['members']
    with pytest.raises(BatchQualityError, match='cannot select'):
        explore('stair', 1, 9, max_members=1)
    with pytest.raises(ValueError, match='candidates'):
        explore('stair', 4, candidates=3)
    with pytest.raises(ValueError, match='variant'):
        roll_request('timber-house', 3, variant='not-a-roof')


def test_make_preserves_pinned_overrides_and_other_sampled_parameters():
    from cli import _request_from_args, build_parser
    args = build_parser().parse_args(['make', 'facade', '--randomize', '--seed', '23', '--variant', 'gothic',
                                      '--param', 'rhythm=central', '--width', '15', '--style', 'classical'])
    actual = _request_from_args(args)
    expected = roll_request('facade', 23, variant='gothic')
    expected.parameters['rhythm'] = 'central'
    expected.width, expected.style = 15, 'classical'
    assert actual == expected


def test_explore_ignores_renumbering_but_detects_a_moved_member():
    from core.architecture.explore import _measure
    result = build(roll_request('stair', 9))
    before = _measure(result)['geometry']
    mesh = result.scene.blocks[0].mesh
    mesh.vertices = mesh.vertices[::-1].copy()
    mesh.faces = len(mesh.vertices) - 1 - mesh.faces
    assert _measure(result)['geometry'] == before
    mesh.apply_translation([.001, 0, 0])
    assert _measure(result)['geometry'] != before
