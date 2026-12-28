"""Structural verification and negative damage tests for Brihadisvara Great Chola Temple."""
from collections import Counter

import numpy as np

from core.architecture import neon_stone_brihadisvara_thanjavur as br
from core.architecture.neon_stone_monuments import builder, block


def _vimana_corbelled_core_is_hollow(parts):
    """Verify the 13-tier Dravidian Srivimana remains hollow inside (r > 1.8 m) from y=22..48 m."""
    corbel_blocks = 0
    for role, m in parts:
        ym = float(m.vertices[:, 1].mean())
        if not (22.0 <= ym <= 48.0):
            continue
        cx = float(m.vertices[:, 0].mean())
        cz = float(m.vertices[:, 2].mean())
        if max(abs(cx), abs(cz)) < 1.8:
            return False
        corbel_blocks += 1
    return corbel_blocks >= 500


def test_hollow_corbel_plug_damage():
    """Plugging the hollow corbelled interior shaft of the 66 m Srivimana must fail verification."""
    parts = list(br.srivimana_tower())
    assert _vimana_corbelled_core_is_hollow(parts)
    plugged = parts + [('granite_ochre', block(-1.2, 1.2, 24.0, 40.0, -1.2, 1.2))]
    assert not _vimana_corbelled_core_is_hollow(plugged)


def test_brihadisvara_thanjavur_integrity():
    counts = Counter()
    min_y, max_y = np.inf, -np.inf
    for role, mesh in builder('brihadisvara_thanjavur')():
        assert mesh.is_volume, f'non-watertight mesh for role {role}'
        counts[role] += 1
        min_y = min(min_y, float(mesh.vertices[:, 1].min()))
        max_y = max(max_y, float(mesh.vertices[:, 1].max()))

    total = sum(counts.values())
    assert total >= 3000, f'expected monumental Chola granite count, got {total}'
    assert counts['granite_ochre'] + counts['granite_light'] >= 800
    assert counts['lingam_black'] + counts['lingam_dark'] >= 6
    assert counts['gold_bright'] >= 8
    assert min_y <= -0.9 and max_y >= 65.0
