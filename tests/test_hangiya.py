from collections import Counter
import numpy as np
import pytest
from core.architecture import hangiya
from core.architecture.timber_monuments import builder


@pytest.mark.parametrize('stroke',[-.65,0,.65])
def test_dovetail(stroke):
    parts = list(hangiya.press(stroke))
    head = next(m for r,m in parts if r=='swallow')
    jaws = [m for r,m in parts if r=='jaw'][:2]
    def captured():
        return all(j.bounds[0,2]>=head.bounds[0,2] and j.bounds[1,2]<=head.bounds[1,2]
                   and sum(np.isclose(j.vertices[:,:2],p).all(1).any()
                           for p in head.vertices[:,:2])==4 for j in jaws)
    assert captured() and head.extents[0]>.18
    jaws[0].apply_translation([0,.04,0])
    assert not captured()
    with pytest.raises(ValueError):
        list(hangiya.press(.66))


def test_drawkey():
    parts = list(hangiya.track())
    key = next(m for r,m in parts if r=='drawkey')
    bores = [m for r,m in parts if r in ('web','fork')]
    def locked():
        return key is not None and len(bores)==3 and all(
            m.euler_number==0 and key.bounds[0,0]<m.bounds[0,0]<m.bounds[1,0]<key.bounds[1,0]
            and all(np.isclose(m.vertices[:,1:],v[1:]).all(1).any() for v in key.vertices)
            for m in bores)
    assert locked()
    key.apply_translation([.15,0,0])
    assert not locked()
    key = None
    assert not locked()


def test_archive():
    counts = Counter(r for r,m in builder('hangiya')())
    assert counts['woodcut']==3456 and counts['matrix']==18 and counts['swallow']==36
    assert counts.total()>50000
