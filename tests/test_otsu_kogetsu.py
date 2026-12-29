import json
import struct
from itertools import product
from collections import Counter
import numpy as np
import pytest
from core.architecture.otsu_kogetsu import axle, members, procession, leaf, PIVOTS
from core.architecture.timber_monuments import builder
from scripts import otsu_kogetsu_plates as plates


def fit(parts):
    shaft,left,pin,right,key = parts
    for s,heel,cotter in [(-1,left,pin),(1,right,key)]:
        for m in (shaft,heel):
            for p in product((-.25,.25),(-.25,.25),(1.7*s,2.3*s)):
                assert np.linalg.norm(m.vertices-p,axis=1).min()<1e-8
        for m,ys in [(shaft,(-.25,.25)),(heel,(-.5,.5)),(cotter,(-.72,.68))]:
            for p in product((-.09,.09),ys,(1.92*s,2.08*s)):
                assert np.linalg.norm(m.vertices-p,axis=1).min()<1e-8


@pytest.mark.parametrize('axis',range(3))
@pytest.mark.parametrize('part',range(5))
def test_damage(axis,part):
    parts = [m for r,m in axle()]
    fit(parts)
    parts[part].apply_translation(.05*np.eye(3)[axis])
    with pytest.raises(AssertionError):
        fit(parts)


def test_stock():
    parts = [m for r,m in axle()]
    assert all(m.is_volume and m.body_count==1 for m in parts)
    assert sum(m.volume for m in parts)==pytest.approx(.25*6+1.08*1.2+2*.4*.18*.16)
    assert .36*np.cos(np.pi/48)>.25*np.sqrt(2)


def test_precinct():
    assert builder('otsu_kogetsu') is members
    c = Counter(r for r,m in members())
    assert c['heel']==c['cotter']==c['race']==20 and c['shaft']==10
    assert c['mat']==1020 and c['kawara']==6*64*76


def test_passage(tmp_path,monkeypatch):
    monkeypatch.setattr(plates,'members',procession)
    path = tmp_path/'moon.glb'
    plates.build(path)
    raw = path.read_bytes()
    end = 20+struct.unpack_from('<I',raw,12)[0]
    doc = json.loads(raw[20:end])
    anim, = doc['animations']
    assert len(anim['channels'])==11
    def samples(ch,n):
        sampler = anim['samplers'][ch['sampler']]
        view = doc['bufferViews'][doc['accessors'][sampler['output']]['bufferView']]
        return np.frombuffer(raw,'<f4',view['byteLength']//4,end+8+view['byteOffset']).reshape(577,n)
    route = samples(anim['channels'][-1],3)
    assert not route[:,:2].any() and np.allclose(route[:,2],np.linspace(0,120,577))
    stock = list(leaf())
    x,y,z = np.vstack([m.vertices for r,m in stock]).T
    for pivot,ch in zip(PIVOTS,anim['channels']):
        node = doc['nodes'][ch['target']['node']]
        offset = doc['nodes'][node['children'][0]]
        assert np.allclose(node['translation'],pivot) and np.allclose(offset['translation'],-np.array(pivot))
        assert len(offset['children'])==len(stock)
        q = samples(ch,4)
        assert np.allclose(np.linalg.norm(q,axis=1),1) and not q[:,:2].any()
        theta = -np.sign(pivot[0])*2*np.arctan2(q[:,2],q[:,3])
        assert theta.min()==0 and np.rad2deg(theta.max())==pytest.approx(74)
        reach = np.cos(theta[:,None])*x-np.sin(theta[:,None])*y
        assert reach.max()<10  # opposite leaf
        near = abs(route[:,2]-60-pivot[2])<=6+abs(z).max()
        assert reach[near].max()<8  # entire four-metre barge envelope
