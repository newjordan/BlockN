import math
import numpy as np
import pytest
import trimesh
from core.architecture import BuildRequest
from core.architecture.cathedral import Cathedral


def balanced(parts, radius, petals):
    # Divide out individual reveals. Test coverage and first moments so a
    # displaced member fails even when its projected area is unchanged.
    total = np.zeros(3)
    for mesh in parts:
        if not mesh.is_volume:
            return False
        area = mesh.volume / mesh.extents[2]
        total += area * np.r_[1, mesh.center_mass[:2]]
    target = 4*petals*radius**2*math.sin(math.pi/(4*petals))
    return np.allclose(total, [target,0,0], atol=1e-6)


@pytest.mark.parametrize('petals', [8,10,12])
def test_pierced_wheel(petals):
    c = Cathedral(BuildRequest(product='gothic-cathedral', detail='concept'))
    radius = c.n*.7
    c.wheel(0,0,0,radius,0,petals)
    parts = []
    for p in c.placements:
        v = np.array(p.parameters['vertices'])*p.dimensions + p.position
        parts.append(trimesh.Trimesh(v, p.parameters['faces']))
    assert balanced(parts,radius,petals)
    assert not balanced(parts[1:],radius,petals)  # missing eye glazing
    k = next(i for i,p in enumerate(c.placements) if p.parameters.get('unit')=='mullion')
    assert not balanced(parts[:k]+parts[k+1:],radius,petals)
    parts[k].apply_translation([.3,0,0])
    assert not balanced(parts,radius,petals)
