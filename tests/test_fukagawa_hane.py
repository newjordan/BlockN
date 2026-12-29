from collections import Counter
from itertools import product
import json
import struct
import numpy as np
import pytest
from core.architecture.fukagawa_hane import housing, leaf, lighter, PIVOTS
from core.architecture.timber_monuments import builder


def check(parts,t):
    for i,(_,m) in enumerate(parts):
        ends = [(-.94,0),(0,.94),(-.94,1.15),(-.94,1.15)][i]
        for d in ((-1,1) if i<2 else (2*i-5,)):
            for a,b,y in product((-1,1),(-.1,.1),ends):
                pt = [d+a*(.1+t*y),y,b]
                assert np.linalg.norm(m.vertices-pt,axis=1).min()<1e-8


@pytest.mark.parametrize('i,d',list(product(range(4),range(3))))
def test_shift(i,d):
    parts = list(housing())
    parts[i][1].apply_translation(.04*np.eye(3)[d])
    with pytest.raises(AssertionError):
        check(parts,.035)


@pytest.mark.parametrize('t',[.01,.035,.06])
def test_stock(t):
    parts = list(housing(t))
    check(parts,t)
    for _,m in parts:
        assert m.is_volume and m.body_count==1
    bore = 12*.46**2*np.sin(np.pi/12)
    heads = .8*.21*(.1+t*1.045)
    assert sum(m.volume for _,m in parts)==pytest.approx(3.2*1.88-bore+heads)


def test_reach():
    c = Counter(r for r,m in builder('fukagawa_hane')())
    assert c['drift']==24 and c['deck']==336 and c['kawara']==32000
    assert c['bale']==129
    axle,*rest = list(leaf(1))
    assert np.linalg.norm(axle[1].vertices[:,:2],axis=1).max()<.46*np.cos(np.pi/24)
    assert max(abs(m.vertices[:,2]).max() for _,m in rest)<3.5


def test_passage(tmp_path,monkeypatch):
    from scripts import fukagawa_hane_plates as plates
    def moving():
        for pivot in PIVOTS:
            for r,m in leaf(-pivot[0]/13):
                yield r,m.apply_translation(pivot)
        for r,m in lighter():
            yield r,m.apply_translation((0,0,-51))
    monkeypatch.setattr(plates,'members',moving)
    path = tmp_path/'reach.glb'
    plates.build(path)
    data = path.read_bytes()
    end = 20+struct.unpack_from('<I',data,12)[0]
    doc = json.loads(data[20:end])
    anim = doc['animations'][0]
    assert len(anim['channels'])==7
    def samples(i,n):
        ch = anim['channels'][i]
        node = doc['nodes'][ch['target']['node']]
        assert len(node['children'])==(119 if i<6 else 412)
        acc = doc['accessors'][anim['samplers'][ch['sampler']]['output']]
        offset = doc['bufferViews'][acc['bufferView']]['byteOffset']
        assert acc['count']==1153
        return np.frombuffer(data,'<f4',n*acc['count'],end+8+offset).reshape(-1,n)
    travel = samples(6,3)[:,2]
    np.testing.assert_allclose(travel,-51*np.cos(np.linspace(0,2*np.pi,1153)),atol=3e-6)
    for i,(x,y,z) in enumerate(PIVOTS):
        q = samples(i,4)
        np.testing.assert_allclose(np.linalg.norm(q,axis=1),1,atol=1e-6)
        angle = -np.sign(x)*2*np.arctan2(q[:,2],q[:,3])
        np.testing.assert_allclose(angle[abs(travel-z)<12.6],np.radians(76),atol=1e-6)
        assert not angle[abs(travel-z)>22.1].any()
        vertices = np.vstack([m.vertices for _,m in leaf(-x/13)])
        world = x+vertices[:,0]*np.cos(angle[:,None])-vertices[:,1]*np.sin(angle[:,None])
        assert (world*np.sign(x)).min()>0
        assert abs(world[abs(travel-z)<12.6]).min()>3.1
