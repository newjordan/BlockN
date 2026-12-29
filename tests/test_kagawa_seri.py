import json
import struct
from collections import Counter
import numpy as np
import pytest
from core.architecture.kagawa_seri import members, collar, traps
from core.architecture.timber_monuments import builder
from scripts import kagawa_seri_plates as plates


def fit(parts):
    for i,m in enumerate(parts):
        for side in ((-1,1) if i<2 else (2*i-5,)):
            for y in [(0,.48,1.2,1.68),(.48,1.2),(0,1.91),(0,1.91)][i]:
                for s in (-1,1):
                    for z in (-.42,-.26):
                        p = [side*(.4+s*(.07+.018*y)),y,z]
                        assert np.linalg.norm(m.vertices-p,axis=1).min()<1e-8


@pytest.mark.parametrize('part',range(4))
@pytest.mark.parametrize('axis',range(3))
def test_damage(part,axis):
    parts = [m for _,m in collar()]
    fit(parts)
    parts[part].apply_translation(.04*np.eye(3)[axis])
    with pytest.raises(AssertionError):
        fit(parts)


def test_stock():
    parts = [m for _,m in collar()]
    assert all(m.is_volume and m.body_count==1 for m in parts)
    assert sum(m.volume for m in parts)==pytest.approx((1.2-.36**2)*1.68+2*.23*.16*(.14+.036*1.795))


def test_precinct():
    assert builder('kagawa_seri') is members
    c = Counter(r for r,m in members())
    assert c['jaw']==c['gate']==c['slide']==c['sill']==36 and c['kusabi']==72
    assert c['tatami']==1440 and c['kawara']==128*124+36*76


def test_wave(tmp_path,monkeypatch):
    monkeypatch.setattr(plates,'members',traps)
    path = tmp_path/'seri.glb'
    plates.build(path)
    raw = path.read_bytes()
    end = 20+struct.unpack_from('<I',raw,12)[0]
    doc = json.loads(raw[20:end])
    anim, = doc['animations']
    assert len(anim['channels'])==9
    for j,ch in enumerate(anim['channels']):
        node = doc['nodes'][ch['target']['node']]
        roles = Counter(doc['nodes'][i]['name'].split('.')[1] for i in node['children'])
        assert roles['seri']==1 and roles['slide']==4 and roles['face']==3 and len(node['children'])==18
        sampler = anim['samplers'][ch['sampler']]
        view = doc['bufferViews'][doc['accessors'][sampler['output']]['bufferView']]
        d = np.frombuffer(raw,'<f4',view['byteLength']//4,end+8+view['byteOffset']).reshape(193,3)
        assert not d[:,::2].any()
        travel = -d[:,1]
        start = 8*(2*(j//3)+j%3)
        assert np.array_equal(travel,travel[::-1]) and np.all(np.diff(travel[:97])>=0)
        assert travel[start]==0 and travel[start+24]==4
        assert np.all(.04-travel>-4) and np.all(5.75-travel>1.68)
