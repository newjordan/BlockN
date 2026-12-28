from collections import Counter
import numpy as np
import pytest
from core.architecture import seiza, timber_monuments


def check(parts):
    by_role = {}
    for role,m in parts:
        assert m.is_volume
        by_role.setdefault(role,[]).append(m.copy().apply_transform(np.linalg.inv(seiza.POLE)))
    assert len(by_role.get('lockbar',[]))==2
    for i,z in enumerate((-6.2,6.2)):
        key = by_role['lockbar'][i].bounds
        for cheek in by_role['cheekpost'][2*i:2*i+2]:
            bore = cheek.vertices[[4,5,6,7,12,13,14,15]]
            assert key[0,0]<bore[:,0].min()<bore[:,0].max()<key[1,0]
            assert np.allclose(key[:,1:], [bore[:,1:].min(0),bore[:,1:].max(0)])
        box = by_role['journal'][i]
        assert np.allclose(box.bounds.mean(0),[0,0,z])
        assert np.isclose(key[0,1],box.bounds[1,1])
    for i in range(3):
        ring = by_role['orbit'+str(i)]
        assert len(ring)==136
        for half in (ring[:68],ring[68:]):
            for a,b in zip(half,half[1:]):
                dist = np.linalg.norm(a.vertices[:,None]-b.vertices,axis=2)
                assert (dist<1e-7).sum()==4


@pytest.mark.parametrize('damage',[None,'withdraw','missing','journal','orbit1'])
def test_polar_train(damage):
    parts = list(seiza.instrument(2))
    if not damage:
        check(parts)
        return
    i = next(i for i,(r,m) in enumerate(parts) if r in (damage,'lockbar' if damage in ('withdraw','missing') else ''))
    if damage=='missing':
        parts.pop(i)
    else:
        parts[i][1].apply_translation([.56,0,0])
    with pytest.raises(AssertionError):
        check(parts)


def test_twin_domes():
    count = Counter(role for role,m in timber_monuments.builder('seiza')())
    assert count['copper']==4560 and count['domerib']==2280
    assert count['mast']==76 and count['axis']==2 and sum(count.values())>10000
