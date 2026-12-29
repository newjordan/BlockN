import json
import struct
from collections import Counter
from itertools import product
import numpy as np
import pytest
from core.architecture.hakodate_fune import cradle, members, GRADE
from core.architecture.timber_monuments import builder
from scripts import hakodate_fune_plates as plates


def fit(parts,p):
    for s,shoe,key in [(-1,*parts[:2]),(1,*parts[2:4])]:
        for dx,z in product((-p,p),repeat=2):
            pt = [2*s+dx,.75,z]
            for m in shoe,parts[-1]:
                assert np.linalg.norm(m.vertices-pt,axis=1).min()<1e-8
        assert np.allclose(key.bounds,[[2*s-p,0,-p],[2*s+p,1.5,p]])


@pytest.mark.parametrize('part',range(5))
@pytest.mark.parametrize('axis',range(3))
def test_damage(part,axis):
    parts = [m for _,m in cradle()]
    fit(parts,.12)
    parts[part].apply_translation(.03*np.eye(3)[axis])
    with pytest.raises(AssertionError):
        fit(parts,.12)


@pytest.mark.parametrize('p',[.08,.12,.18])
def test_lap(p):
    parts = [m for _,m in cradle(p)]
    fit(parts,p)
    assert all(m.is_volume and m.body_count==1 for m in parts)
    assert sum(m.volume for m in parts)==pytest.approx(2*4+6-2*.5)


def test_launch():
    assert builder('hakodate_fune') is members
    counts = Counter()
    for r,m in members():
        counts[r]+=1
        v = (m.vertices-GRADE[:3,3])@GRADE[:3,:3]
        if r=='way':
            assert v[:,1].max()==pytest.approx(0)
            assert np.allclose(v[:,2].min(),-62) and np.allclose(v[:,2].max(),62)
        if counts['skid']:
            assert abs(v[:,0]).max()<6.49 and v[:,1].min()>-1e-8
            assert v[:,2].min()>=-62 and v[:,2].max()+64<=62
            if r=='skid':
                assert 1.5<=abs(v[:,0]).min() and abs(v[:,0]).max()<=2.5
                assert v[:,1].min()==pytest.approx(0)
    assert counts['rib']==1792 and counts['key']==20 and counts['way']==2
    assert counts['indigo']+counts['red']>=4320 and counts['seat']==864


def test_motion(tmp_path,monkeypatch):
    from core.architecture.hakodate_fune import action
    monkeypatch.setattr(plates,'members',action)
    path = tmp_path/'launch.glb'
    plates.build(path)
    check(path)


def check(path):
    raw = path.read_bytes()
    end = 20+struct.unpack_from('<I',raw,12)[0]
    doc = json.loads(raw[20:end])
    anim, = doc['animations']
    ch, = anim['channels']
    node = doc['nodes'][ch['target']['node']]
    assert ch['target']['path']=='translation'
    assert sum('.rib.' in doc['nodes'][i]['name'] for i in node['children'])==1792
    acc = doc['accessors'][anim['samplers'][ch['sampler']]['output']]
    view = doc['bufferViews'][acc['bufferView']]
    q = np.frombuffer(raw,'<f4',view['byteLength']//4,end+8+view['byteOffset']).reshape(1153,3)
    expected = 32*(1-np.cos(np.linspace(0,2*np.pi,1153)))
    assert np.allclose(q,expected[:,None]*GRADE[:3,2],atol=3e-6,rtol=0)
