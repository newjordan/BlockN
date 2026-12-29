import json
import struct
from itertools import product
from collections import Counter
import numpy as np
import pytest
from core.architecture.kanazawa_tsuri import collar, members, fans, GROVE
from core.architecture.timber_monuments import builder
from scripts import kanazawa_tsuri_plates as plates


def fit(parts):
    for i,x in enumerate((-.49,.49)):
        for m,ys in zip([*parts[:2],parts[i+2]],[(-.36,0),(0,.36),(-.43,.36)]):
            for p in product((x-.08,x+.08),ys,(-.09,.09)):
                assert np.linalg.norm(m.vertices-p,axis=1).min()<1e-8


@pytest.mark.parametrize('axis',range(3))
@pytest.mark.parametrize('part',range(4))
def test_damage(axis,part):
    parts = [m for r,m in collar()]
    fit(parts)
    parts[part].apply_translation(.05*np.eye(3)[axis])
    with pytest.raises(AssertionError):
        fit(parts)


def test_stock():
    parts = [m for r,m in collar()]
    assert all(m.is_volume and m.body_count==1 for m in parts)
    assert sum(m.volume for m in parts)==pytest.approx((1.56**2-.44**2)*.72+2*.18*(.16*.07+.3*.13))
    for m in parts:
        assert np.abs(m.vertices[:,[0,2]]).max(axis=1).min()>=.22


def test_precinct():
    assert builder('kanazawa_tsuri') is members
    c = Counter(r for r,m in members())
    assert c['heel']==c['capjaw']==12 and c['drift']==24
    assert c['stay']==432 and c['kawara']>=16224


def test_deployment(tmp_path,monkeypatch):
    monkeypatch.setattr(plates,'members',fans)
    path = tmp_path/'winter.glb'
    plates.build(path)
    raw = path.read_bytes()
    end = 20+struct.unpack_from('<I',raw,12)[0]
    doc = json.loads(raw[20:end])
    anim, = doc['animations']
    assert len(anim['channels'])==24
    def samples(ch):
        sampler = anim['samplers'][ch['sampler']]
        view = doc['bufferViews'][doc['accessors'][sampler['output']]['bufferView']]
        return np.frombuffer(raw,'<f4',view['byteLength']//4,end+8+view['byteOffset']).reshape(577,3)
    nodes = doc['nodes']
    for i in range(len(GROVE)):
        jaw,fan = anim['channels'][2*i:2*i+2]
        a,b = [nodes[c['target']['node']] for c in (jaw,fan)]
        offset = nodes[b['children'][0]]
        assert len(a['children'])==4 and len(offset['children'])==36
        assert b['translation']==[0,5,0] and offset['translation']==[0,-5,0]
        d,s = samples(jaw),samples(fan)
        assert not d[:,::2].any() and (s[:,::2]==1).all()
        assert np.allclose(19+d[:,1],5+14*s[:,1],atol=2e-6,rtol=0)
        assert d[0,1]==d[-1,1]==0 and d[:,1].min()==pytest.approx(-8,abs=.001)
        assert abs(d[:,1].argmin()/24-8-.65*i)<.022
