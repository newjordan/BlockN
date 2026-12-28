"""Structural & negative damage tests for Sainte-Chapelle Rayonnant Reliquary."""
from collections import Counter
import numpy as np
import pytest

from core.architecture import neon_cathedral_sainte_chapelle as sc
from core.architecture.neon_cathedral_monuments import STREAMS, builder


def _collect():
    return list(builder("sainte_chapelle")())


def test_registry_and_watertight_members():
    assert "sainte_chapelle" in STREAMS
    parts = _collect()
    assert len(parts) >= 3000, f"Expected monumental member count >= 3000, got {len(parts)}"
    counts = Counter()
    for role, mesh in parts:
        assert mesh.is_volume, f"Non-watertight mesh for role {role}"
        assert mesh.volume > 0
        counts[role] += 1
    # Must contain authentic Gothic components across both storeys
    for req in ("paint_blue", "gold", "glass_blue", "glass_red", "tracery", "buttress", "slate", "lead", "timber"):
        assert counts[req] >= 20, f"Missing/sparse required architectural role {req}: {counts[req]}"


def test_two_storey_proportions_and_spire_height():
    parts = _collect()
    all_v = np.vstack([m.vertices for _, m in parts])
    ymin, ymax = all_v[:, 1].min(), all_v[:, 1].max()
    assert -0.05 <= ymin <= 0.05
    assert ymax >= 54.0, f"Flèche spire should soar above 54 m, got {ymax:.2f}"
    # Verify upper vault bosses sit near UPPER_CROWN
    gold_high = [m for r, m in parts if r == "gold" and 27.0 <= m.centroid[1] <= 28.2 and abs(m.centroid[0]) < 0.5]
    assert len(gold_high) >= 5, "Expected 4 nave vault bosses + 1 apse umbrella boss"


def _is_upper_boss(role, mesh):
    return (
        role == "gold"
        and len(mesh.vertices) >= 16
        and 27.2 <= mesh.centroid[1] <= 28.0
        and abs(mesh.centroid[0]) < 0.25
    )


def _upper_vault_supported(parts):
    """Verify every upper chapel quadripartite vault boss is centered over the nave and flanked by clustered piers."""
    piers = np.array([m.centroid for r, m in parts if r == "limestone" and 12.0 < m.centroid[1] < 20.0 and 4.5 < abs(m.centroid[0]) < 6.0])
    bosses = [m.centroid for r, m in parts if _is_upper_boss(r, m)]
    expected_zs = (-9.0, -3.0, 3.0, 9.0, 12.0)
    if len(bosses) != len(expected_zs) or len(piers) < 10:
        return False
    for ez in expected_zs:
        if not any(abs(b[2] - ez) < 0.2 for b in bosses):
            return False
    # Check that each nave bay boss has clustered wall piers on both +X and -X sides within bay span
    for b in bosses:
        if b[2] < sc.APSE_CZ - 0.5:
            near_z = piers[np.abs(piers[:, 2] - b[2]) <= 3.6]
            if not (np.any(near_z[:, 0] > 4.5) and np.any(near_z[:, 0] < -4.5)):
                return False
    # Check that lower crypt colonnade columns exist under the upper floor
    crypt_cols = [m.centroid for r, m in parts if r == "paint_blue" and 1.2 < m.centroid[1] < 3.5 and 2.5 < abs(m.centroid[0]) < 3.6]
    if len(crypt_cols) < 10:
        return False
    return True


def test_negative_damage_checks():
    parts = _collect()
    assert _upper_vault_supported(parts)

    # Damage 1: removing crypt colonnade columns fails structural check
    no_crypt_cols = [
        (r, m) for r, m in parts
        if not (r == "paint_blue" and 1.2 < m.centroid[1] < 3.5 and 2.5 < abs(m.centroid[0]) < 3.6)
    ]
    assert not _upper_vault_supported(no_crypt_cols)

    # Damage 2: removing one side of upper clustered piers fails structural check
    missing_north_piers = [
        (r, m) for r, m in parts
        if not (r == "limestone" and 12.0 < m.centroid[1] < 20.0 and m.centroid[0] < -4.5)
    ]
    assert not _upper_vault_supported(missing_north_piers)

    # Damage 3: displacing a vault keystone boss breaks alignment
    shifted = []
    displaced_one = False
    for r, m in parts:
        if not displaced_one and _is_upper_boss(r, m):
            m2 = m.copy()
            m2.apply_translation([0.0, 2.5, 0.0])
            shifted.append((r, m2))
            displaced_one = True
        else:
            shifted.append((r, m))
    assert displaced_one and not _upper_vault_supported(shifted)
