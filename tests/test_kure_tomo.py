import json
import struct
from itertools import product
from collections import Counter
import numpy as np
import pytest
from core.architecture.kure_tomo import trunnion, members, procession, shutter, PIVOTS
from core.architecture.timber_monuments import builder
from scripts import kure_tomo_plates as plates


def fit(parts):
    shaft,left,pin,right,key = parts
    for s,eye,cotter in [(-1,left,pin),(1,right,key)]:
        for m in (shaft,eye):
            for p in product((8.2*s,8.8*s),(-.32,.32),(-.32,.32)):
                assert np.linalg.norm(m.vertices-p,axis=1).min()<1e-8
        for m,ys in [(shaft,(-.32,.32)),(eye,(-.7,.7)),(cotter,(-.7,.7))]:
            for p in product((8.4*s,8.6*s),ys,(-.09,.09)):
                assert np.linalg.norm(m.vertices-p,axis=1).min()<1e-8


@pytest.mark.parametrize('axis',range(3))
@pytest.mark.parametrize('part',range(5))
def test_damage(axis,part):
    parts = [m for r,m in trunnion()]
    fit(parts)
    parts[part].apply_translation(.05*np.eye(3)[axis])
    with pytest.raises(AssertionError):
        fit(parts)


def test_stock():
    parts = [m for r,m in trunnion()]
    assert all(m.is_volume and m.body_count==1 for m in parts)
    assert sum(m.volume for m in parts)==pytest.approx(20.04*.64**2+1.2*1.4*1.02+2*.6*.18*.15)
    assert .47*np.cos(np.pi/48)>.32*np.sqrt(2)


def test_precinct():
    assert builder('kure_tomo') is members
    c = Counter(r for r,m in members())
    assert c['eye']==c['key']==c['race']==12 and c['axle']==6
    assert c['keel']==3 and c['kawara']==3*66*124


def test_passage(tmp_path,monkeypatch):
    monkeypatch.setattr(plates,'members',procession)
    path = tmp_path/'fleet.glb'
    plates.build(path)
    raw = path.read_bytes()
    end = 20+struct.unpack_from('<I',raw,12)[0]
    doc = json.loads(raw[20:end])
    anim, = doc['animations']
    assert len(anim['channels'])==9
    def samples(ch,n):
        sampler = anim['samplers'][ch['sampler']]
        view = doc['bufferViews'][doc['accessors'][sampler['output']]['bufferView']]
        return np.frombuffer(raw,'<f4',view['byteLength']//4,end+8+view['byteOffset']).reshape(577,n)
    stock = list(shutter())
    x,y,z = np.vstack([m.vertices for r,m in stock]).T
    for i,(pivot,ch) in enumerate(zip(PIVOTS,anim['channels'])):
        route = samples(anim['channels'][6+i//2],3)
        assert not route[:,:2].any() and np.allclose(route[:,2],np.clip(np.linspace(0,120,577)-2*(i//2),0,110))
        node = doc['nodes'][ch['target']['node']]
        offset = doc['nodes'][node['children'][0]]
        assert np.allclose(node['translation'],pivot) and np.allclose(offset['translation'],-np.array(pivot))
        assert len(offset['children'])==len(stock)
        q = samples(ch,4)
        assert np.allclose(np.linalg.norm(q,axis=1),1) and not q[:,1:3].any()
        theta = -np.sign(pivot[2])*2*np.arctan2(q[:,0],q[:,3])
        assert theta.min()==0 and np.rad2deg(theta.max())==pytest.approx(90)
        near = abs(route[:,2]-55-pivot[2])<=22
        bottom = 13+np.cos(theta[:,None])*y-np.sin(theta[:,None])*z
        assert bottom.min()>0 and bottom[near].min()>10.2
