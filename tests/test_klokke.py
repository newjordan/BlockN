from collections import Counter
import numpy as np
import pytest
from core.architecture import klokke, stave
from core.architecture.timber_monuments import builder


@pytest.mark.parametrize('damage',['missing','withdraw','lift','head'])
def test_crossing(damage):
    frame = list(stave.stave_frame(2))
    parts = dict(klokke.keyed(dict(frame)['pin']))
    bolt = parts['bolt']
    assert bolt.is_volume and bolt.euler_number==0
    blades = [m for r,m in frame if r=='scissor']
    def locked():
        if 'tusk' not in parts:
            return False
        key = parts['tusk']
        if not np.isclose(parts['head'].bounds[1,2],blades[0].bounds[0,2]):
            return False
        if not np.isclose(key.bounds[0,2],blades[1].bounds[1,2]):
            return False
        for x in bolt.bounds[:,0]:
            section = key.section([1,0,0],[x,0,0])
            if section is None:
                return False
            rim = bolt.vertices[np.isclose(bolt.vertices[:,0],x)&(bolt.vertices[:,2]>=2.24)&(bolt.vertices[:,2]<2.4)]
            if not np.allclose(section.bounds,[rim.min(0),rim.max(0)]):
                return False
        return True
    assert locked()
    if damage=='missing':
        parts.pop('tusk')
    elif damage=='head':
        parts['head'].apply_translation([0,0,-.1])
    else:
        parts['tusk'].apply_translation([-.05,0,0] if damage=='withdraw' else [0,.01,0])
    assert not locked()


def test_yoke():
    parts = list(klokke.tower())
    bells = [m for r,m in parts if r=='bronze']
    yoke = dict(parts)['yoke']
    def hung():
        return all(np.isclose(m.bounds[1,1],yoke.bounds[0,1]) for m in bells)
    assert len(bells)==3 and hung()
    bells[1].apply_translation([0,-.2,0])
    assert not hung()


def test_minster():
    counts = Counter(r for r,m in builder('klokke')())
    assert counts['scissor']==20 and counts['bolt']==counts['tusk']==10
    assert counts['porch']==16 and counts['jack']==50 and counts['belt']==16
    assert counts.total()>17000
