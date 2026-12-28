import numpy as np
import pytest

from core.architecture.castleworks import checks
from scripts.grille_plates import export, gate, inspect, reload_parts, Bounds


def test_rigid_drop(tmp_path):
    leaves = []
    for mode in ('raised', 'lowered'):
        path = tmp_path / f'{mode}.glb'
        export(path, mode)
        parts = reload_parts(path)
        inspect({k: Bounds(*m.bounds) for k, m in parts.items()}, mode)
        leaves.append(np.stack([parts[k].bounds for k in sorted(parts) if '.portcullis.' in k]))
    assert leaves[0].shape == (10, 2, 3)
    assert np.allclose(leaves[0]-leaves[1], [0, 2.4, 0], atol=1e-6)


@pytest.mark.parametrize('mode', ['raised', 'lowered'])
def test_broken_suspension(mode):
    parts = gate(mode).placements

    def seated(row):
        return dict((code, ok) for code, ok, *_ in checks(row))[mode+'_grille']

    assert seated(parts)
    for role in ('gate_chain', 'gate_header', 'gate_guide', 'portcullis'):
        p = next(p for p in parts if p.role == role)
        assert not seated([a for a in parts if a is not p])
    chain = next(p for p in parts if p.role == 'gate_chain')
    x, y, z = chain.position
    chain.position = x+.22, y, z
    assert not seated(parts)
