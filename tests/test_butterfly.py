from dataclasses import replace
from itertools import product
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
import trimesh

from core.architecture import BuildRequest, build
from core.architecture.butterfly import Butterfly, FALL, SHEET, PRODUCT, PROFILES, SIZE, rule_checks
from core.architecture.historic import roll_request


@pytest.mark.parametrize('w,h,d,profile', list(product(*SIZE.values(), PROFILES)))
def test_envelope_and_clearance(w, h, d, profile):
    request = BuildRequest(product=PRODUCT, width=w, height=h, depth=d, seed=24,
                           parameters={'wing-profile': profile})
    result = build(request)
    assert result.quality.status == 'pass'
    assert result.quality.metrics['bounds_size'] == pytest.approx((w, h, d), abs=1e-5)
    frames, _ = Butterfly(request).layout()
    assert max(np.diff(frames)) <= 3.78
    for p in result.document.placements:
        if p.role in ('arm', 'head'):
            assert p.position[1]-p.dimensions[1]/2-.16 > 2.2


def test_replay_growth_and_damage():
    request = roll_request(PRODUCT, 23)
    short, long = [Butterfly(replace(request, depth=d)).compose() for d in SIZE['depth']]
    assert Butterfly(short.request).compose().fingerprint() == short.fingerprint()
    assert Butterfly(replace(short.request, seed=24)).compose().fingerprint() != short.fingerprint()
    for role in ('pier', 'arm', 'pan', 'gutter'):
        assert sum(p.role == role for p in long.placements) > sum(p.role == role for p in short.placements)
    arm = next(p for p in short.placements if p.role == 'arm')
    invert = next(p for p in short.placements if p.parameters.get('part') == 'invert')
    assert (invert.dimensions[1]-SHEET)/invert.dimensions[2] == pytest.approx(FALL)
    shifted = replace(invert, position=(invert.position[0]+.1, *invert.position[1:]))
    damaged = replace(short, placements=[p for p in short.placements if p.id not in (arm.id, invert.id)]+[shifted])
    assert {code for code, ok, *_ in rule_checks(damaged, None) if not ok} == {
        'complete_spine_frames', 'continuous_valley'}


def test_export_bundle(tmp_path):
    run = subprocess.run([sys.executable, '-m', 'blockn', 'make', PRODUCT, '--seed', '23',
                          '--variant', 'grey-concrete-and-lead', '--param', 'wing-profile=steep-wings',
                          '--bundle', str(tmp_path/'platform'), '--json-summary'],
                         capture_output=True, text=True, check=True, timeout=30)
    summary = json.loads(run.stdout)
    assert not run.stderr and summary['quality'] == 'pass'
    assert set(summary['substances']) == {'lead-sheet', 'cast-concrete'}
    artifacts = summary['artifacts']
    assert set(artifacts) == {'glb', 'architecture', 'quality', 'construction', 'manifest', 'physics'}
    assert all(Path(path).stat().st_size for path in artifacts.values())
    assert trimesh.load_scene(artifacts['glb']).extents == pytest.approx((7., 4.6, 16.), abs=1e-5)
