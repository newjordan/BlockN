import json
import struct
from collections import Counter
import numpy as np
import pytest
from core.architecture.sendai_ama import hub, members, petal, stars, hinge, STATIONS
from core.architecture.timber_monuments import builder
from scripts import sendai_ama_plates as plates


def fit(parts):
    for j in range(2):
        for m,r in zip([*parts[:2],parts[j+2]],(1.2,.4,1.55)):
            for a in (-r,r):
                for b in (-.12,.12):
                    for c in (-.12,.12):
                        p = [a,b-.3,c] if not j else [c,b+.3,a]
                        assert np.linalg.norm(m.vertices-p,axis=1).min()<1e-8


@pytest.mark.parametrize('axis',range(3))
@pytest.mark.parametrize('part',range(4))
def test_damage(axis,part):
    parts = [m for r,m in hub()]
    fit(parts)
    parts[part].apply_translation(.05*np.eye(3)[axis])
    with pytest.raises(AssertionError):
        fit(parts)


def test_stock():
    parts = [m for r,m in hub()]
    assert all(m.is_volume and m.body_count==1 for m in parts)
    assert sum(m.volume for m in parts)==pytest.approx((2.4**2-.8**2)*1.44+.8**2*4+2*.24**2*.7)


def test_avenue():
    assert builder('sendai_ama') is members
    c = Counter(r for r,m in members())
    assert c['boss']==c['eastkey']==c['northkey']==7
    assert c['eye']==c['axle']==35 and c['rib']==420
    assert c['kawara']==6*36*84+7*24*52


def test_relay(tmp_path,monkeypatch):
    monkeypatch.setattr(plates,'members',stars)
    path = tmp_path/'ama.glb'
    plates.build(path)
    raw = path.read_bytes()
    end = 20+struct.unpack_from('<I',raw,12)[0]
    doc = json.loads(raw[20:end])
    anim, = doc['animations']
    assert len(anim['channels'])==35
    for k,ch in enumerate(anim['channels']):
        i,j = divmod(k,5)
        pivot,axis = hinge(STATIONS[i],j)
        node = doc['nodes'][ch['target']['node']]
        offset = doc['nodes'][node['children'][0]]
        assert np.allclose(node['translation'],pivot) and np.allclose(offset['translation'],-np.array(pivot))
        assert len(offset['children'])==38
        sampler = anim['samplers'][ch['sampler']]
        view = doc['bufferViews'][doc['accessors'][sampler['output']]['bufferView']]
        q = np.frombuffer(raw,'<f4',view['byteLength']//4,end+8+view['byteOffset']).reshape(289,4)
        assert np.allclose(np.linalg.norm(q,axis=1),1)
        assert np.allclose(np.cross(q[:,:3],axis),0,atol=1e-7)
        angle = 2*np.arctan2(q[:,:3]@axis,q[:,3])
        assert angle.argmin()==24*(i+3) and angle.min()==pytest.approx(np.deg2rad(-62))
        assert np.allclose(angle[[0,-1]],0)
    # All vertices remain inside their convex angular sector and short of the next bay.
    x,y,z = np.vstack([m.vertices for _,m in petal('rose')]).T
    radius = 2+x*np.cos(angle[:,None])-y*np.sin(angle[:,None])
    assert np.all(abs(z)<radius*np.tan(np.pi/5))
    assert np.hypot(radius,z).max()<9
