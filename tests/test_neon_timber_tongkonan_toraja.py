"""Structural & joinery verification tests for Sulawesi Royal Tongkonan & Alang Compound."""
from collections import Counter
import numpy as np
import pytest

from core.architecture import neon_timber_tongkonan_toraja as toraja
from core.architecture.neon_timber_monuments import STREAMS, builder


def _pierced_pile_fitted(parts):
    """Verify exact orthogonal through-mortise seating of lentong pile, roroan ties, pato & pins."""
    # First 8 solids form the slotted ironwood pile; remaining 5 are roroan_x, roroan_z, pato, pin_x, pin_z
    pile_parts = parts[:8]
    rx, rz, pato, pin_x, pin_z = parts[8:]
    for m in parts:
        if not m.is_volume or m.volume <= 0:
            return False

    # 1. Pile envelope spans x,z in [-0.20, 0.20], y in [-0.50, 1.34]
    if not (np.isclose(min(m.bounds[0, 1] for m in pile_parts), -0.50, atol=1e-5)
            and np.isclose(max(m.bounds[1, 1] for m in pile_parts), 1.34, atol=1e-5)):
        return False

    # 2. Longitudinal tie roroan_x pierces lower X-mortise y=[0.20, 0.46], Z=[-0.08, 0.08]
    if not np.allclose(rx.bounds, [[-1.45, 0.20, -0.08], [1.45, 0.46, 0.08]], atol=1e-5):
        return False

    # 3. Transverse tie roroan_z pierces upper Z-mortise y=[0.66, 0.92], X=[-0.08, 0.08]
    if not np.allclose(rz.bounds, [[-0.08, 0.66, -1.45], [0.08, 0.92, 1.45]], atol=1e-5):
        return False

    # 4. Notched floor girder (pato) seats flush on pile shoulder y=1.18 with tenon pocket up to y=1.34
    if not np.allclose(pato.bounds, [[-1.40, 1.18, -0.16], [1.40, 1.54, 0.16]], atol=1e-5):
        return False
    pocket = pato.vertices[np.isclose(pato.vertices[:, 1], 1.34, atol=1e-5)]
    if not (len(pocket) >= 4 and np.allclose([pocket[:, 0].min(), pocket[:, 0].max()], [-0.10, 0.10], atol=1e-5)):
        return False

    # 5. Locking hardwood pins sit cleanly outside the pile cheeks through roroan_x and roroan_z
    if not (np.allclose(pin_x.bounds, [[0.24, 0.10, -0.05], [0.34, 0.56, 0.05]], atol=1e-5)
            and np.allclose(pin_z.bounds, [[-0.05, 0.56, 0.24], [0.05, 1.02, 0.34]], atol=1e-5)):
        return False

    return True


@pytest.mark.parametrize('piece', range(8, 13))
@pytest.mark.parametrize('axis', np.eye(3))
def test_tongkonan_pierced_pile_negative_damage(piece, axis):
    """Displacing any roroan tie-beam, pato girder, or pasak locking pin must break the fit."""
    parts = [m for _, m in toraja.austronesian_pierced_pile_joint()]
    assert _pierced_pile_fitted(parts)
    parts[piece].apply_translation(0.05 * axis)
    assert not _pierced_pile_fitted(parts)


def test_tongkonan_and_alang_compound_structure():
    assert 'tongkonan_toraja' in STREAMS

    counts = Counter()
    max_y = -np.inf
    total = 0
    for role, mesh in builder('tongkonan_toraja')():
        assert mesh.is_volume, f'Non-watertight mesh in role {role}'
        counts[role] += 1
        total += 1
        max_y = max(max_y, float(mesh.bounds[1, 1]))

    assert total >= 3000
    assert 15.5 <= max_y <= 18.0  # Towering soaring boat-prow apex!
    # 24 substructure ironwood piles + 8 interior wall posts = 32 pile solids
    assert counts['pile'] == 32
    # 6 smooth cylindrical palm-trunk stilts on companion Alang rice granary
    assert counts['palm'] == 6
    # Two towering free-standing tulak somba prow masts on Royal Tongkonan
    assert counts['mast'] == 2
    # Abundant split-bamboo hyperbolic roof tiles
    assert counts['bambu'] + counts['bambuDark'] + counts['thatch'] >= 2200
    # Torajan 4-color ancestral polychromy (ebony, red, gold, white)
    assert counts['red'] > 20 and counts['gold'] > 10 and counts['white'] > 20 and counts['ebony'] > 60
