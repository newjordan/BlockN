import json
import struct
from itertools import product
from collections import Counter
import numpy as np
import pytest
from core.architecture.awa_sensu import lock, members, leaf, LEAVES, STATIONS
from core.architecture.timber_monuments import builder
from scripts import awa_sensu_plates as plates


def fit(parts,t):
    post,arm,key = parts
    def has(m,p):
        assert np.linalg.norm(m.vertices-p,axis=1).min()<1e-8
    for x,h,z in product((-11.6,-10.4),(9,9.8),(-.3,.3)):
        for m in (post,arm):
            has(m,[x,h,z])
    for m,levels in [(arm,(9,9.8)),(key,(8.6,10.2))]:
        for h,z in product(levels,(-.15,.15)):
            has(m,[-12-t*(h-9.4),h,z])
            has(m,[-11.6,h,z])


@pytest.mark.parametrize('part',range(3))
@pytest.mark.parametrize('axis',range(3))
def test_damage(part,axis):
    parts = [m for r,m in lock()]
    fit(parts,.1)
    parts[part].apply_translation(np.eye(3)[axis]*.04)
    with pytest.raises(AssertionError):
        fit(parts,.1)


@pytest.mark.parametrize('t',[.06,.1,.2])
def test_stock(t):
    parts = [m for r,m in lock(t)]
    fit(parts,t)
    assert all(m.is_volume and m.body_count==1 for m in parts)
    stock = 11*1.2**2+1.9*1.2+.8*.6+.4*.3*.8
    assert sum(m.volume for m in parts)==pytest.approx(stock)


def test_street():
    assert builder('awa_sensu') is members
    c = Counter(r for r,m in members())
    assert (c['kusabi'],c['eye'],c['seat'],c['kawara'])==(10,150,400,12000)
    top = 10
    for j in LEAVES:
        v = np.vstack([m.vertices for r,m in leaf(j)])
        assert v[:,1].min()>=top-1e-9
        top = v[:,1].max()
        assert np.linalg.norm(v[:,[0,2]]+[9,0],axis=1).max()<9
    assert top==pytest.approx(12.38)  # captured flush against cap


def test_motion(tmp_path,monkeypatch):
    from core.architecture.awa_sensu import fans
    monkeypatch.setattr(plates,'members',fans)
    path = tmp_path/'wave.glb'
    plates.build(path)
    check(path)


def check(path):
    raw = path.read_bytes()
    end = 20+struct.unpack_from('<I',raw,12)[0]
    doc = json.loads(raw[20:end])
    anim, = doc['animations']
    assert len(anim['channels'])==150
    def data(n):
        acc = doc['accessors'][n]
        view = doc['bufferViews'][acc['bufferView']]
        return np.frombuffer(raw,'<f4',view['byteLength']//4,end+8+view['byteOffset']).reshape(385,-1)
    moved = set()
    for i,ch in enumerate(anim['channels']):
        node = doc['nodes'][ch['target']['node']]
        assert len(node['children'])==92
        moved.update(node['children'])
        s,z = STATIONS[i//15]
        j = LEAVES[i%15]
        np.testing.assert_allclose(node['translation'],[-9*s,10.07+(j+7)*.16,z])
        sampler = anim['samplers'][ch['sampler']]
        time = data(sampler['input'])[:,0].astype(float)
        np.testing.assert_allclose(time,np.linspace(0,16,385))
        q = data(sampler['output'])
        np.testing.assert_allclose(q[0],node['rotation'],atol=1e-7)
        np.testing.assert_allclose(np.linalg.norm(q,axis=1),1,atol=1e-7)
        np.testing.assert_allclose(q[:,1],
                                   np.sin(j*(.05+.041*np.cos(time*np.pi/8-z*np.pi/50))),atol=1e-7)
    assert len(moved)==13800
