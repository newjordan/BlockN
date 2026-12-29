import json
import struct
from collections import Counter
import numpy as np
import pytest
from core.architecture.awa_fusuma import members, track, scenery
from core.architecture.timber_monuments import builder
from scripts import awa_fusuma_plates as plates


def fit(parts):
    for i,m in enumerate(parts):
        for x in ((-1.4,1.4) if i<2 else (2.8*(i-2)-1.4,)):
            for y in [(0,.16),(.16,.56),(0,.68),(0,.68)][i]:
                for s in (-1,1):
                    for z in (-.37,-.23):
                        p = [x+s*(.09+.04*y),y,z]
                        assert np.linalg.norm(m.vertices-p,axis=1).min()<1e-8


@pytest.mark.parametrize('part',range(4))
@pytest.mark.parametrize('axis',range(3))
def test_damage(part,axis):
    parts = [m for _,m in track()]
    fit(parts)
    parts[part].apply_translation(.04*np.eye(3)[axis])
    with pytest.raises(AssertionError):
        fit(parts)


def test_stock():
    parts = [m for _,m in track()]
    assert all(m.is_volume and m.body_count==1 for m in parts)
    stock = 4*(.9*.56-.2*.26)
    assert sum(m.volume for m in parts)==pytest.approx(stock+2*.12*.14*(.18+.08*.62))


def test_precinct():
    assert builder('awa_fusuma') is members
    c = Counter(r for r,m in members())
    assert c['bed']==c['lip']==72 and c['drift']==144
    assert c['tatami']==950 and c['kawara']==84*124+88*4*27


def test_scenes(tmp_path,monkeypatch):
    monkeypatch.setattr(plates,'members',scenery)
    path = tmp_path/'awa.glb'
    plates.build(path)
    raw = path.read_bytes()
    end = 20+struct.unpack_from('<I',raw,12)[0]
    doc = json.loads(raw[20:end])
    anim, = doc['animations']
    assert len(anim['channels'])==6
    for j,ch in enumerate(anim['channels']):
        node = doc['nodes'][ch['target']['node']]
        roles = Counter(doc['nodes'][i]['name'].split('.')[1] for i in node['children'])
        assert sum(roles.values())==1744 and roles['rail']==roles['stile']==2
        sampler = anim['samplers'][ch['sampler']]
        view = doc['bufferViews'][doc['accessors'][sampler['output']]['bufferView']]
        d = np.frombuffer(raw,'<f4',view['byteLength']//4,end+8+view['byteOffset']).reshape(193,3)
        assert not d[:,1:].any()
        travel = d[:,0]*(2*(j%2)-1)
        assert np.array_equal(travel,travel[::-1]) and np.all(np.diff(travel[:97])>=0)
        assert travel[32*(j//2)]==0 and travel[32*(j//2)+24]==pytest.approx(11.9)
        assert np.all(travel+12<24)
