from collections import Counter
import numpy as np
import pytest
from core.architecture.kumano_sando import fan
from core.architecture.timber_monuments import builder


def fit(parts):
    *arms,rail = parts
    assert all(m.is_volume and m.body_count==1 for m in parts)
    assert np.allclose(rail.bounds,[[-1.62,0,1.6],[1.62,.56,2]])
    for s,m in zip((-1,0,1),arms):
        for z in (1.6,2):
            for side in (-.13,.13):
                p = [s*(.48+.3*z)+side,.31,z]
                for stock in (rail,m):
                    assert np.linalg.norm(stock.vertices-p,axis=1).min()<1e-9
    assert sum(m.volume for m in parts)==pytest.approx(.56*(3*.26*2.73+3.24*.4-3*.26*.4))


@pytest.mark.parametrize('i',range(4))
@pytest.mark.parametrize('axis',range(3))
def test_damage(i,axis):
    parts = [m for _,m in fan()]
    fit(parts)
    parts[i].apply_translation(.04*np.eye(3)[axis])
    with pytest.raises(AssertionError):
        fit(parts)


def test_ascent():
    counts = Counter()
    steps = []
    for role,m in builder('kumano_sando')():
        counts[role] += 1
        if role=='approach':
            steps.append(m.bounds[1,1])
    assert np.allclose(steps,np.arange(1,101)/5)
    assert counts['ogi']==324 and counts['saddle']==counts['hashira']==108
    assert counts['kusabi']==216 and counts['ridge']==3
    assert counts['kawara']>28000
