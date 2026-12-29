from collections import Counter
from itertools import product
import json
import struct
import numpy as np
import pytest
from core.architecture.fukui_wagasa import A, fork, arm, members, SITES
from core.architecture.timber_monuments import builder
from scripts import fukui_wagasa_plates as plates


def fit(parts,w):
    body,key,bush,eye = parts
    for m,ends in ((body,(-.18,-.08,.08,.18)),(key,(-.21,.21)),(bush,(-.08,.08))):
        for p in product((1-w,1+w),(-w,w),ends):
            assert np.linalg.norm(m.vertices-p,axis=1).min()<1e-8
    radius = np.linalg.norm(eye.vertices[:,:2]-[1,0],axis=1)
    assert radius.min()*np.cos(np.pi/48)>.055
    assert np.abs(eye.vertices[:,2]).max()<.08
    assert radius.max()<.19


@pytest.mark.parametrize('part',range(4))
@pytest.mark.parametrize('axis',range(3))
def test_damage(part,axis):
    parts = [m for _,m in fork()]+[next(arm(False))[1]]
    fit(parts,.032)
    parts[part].apply_translation(.04*np.eye(3)[axis])
    with pytest.raises(AssertionError):
        fit(parts,.032)


@pytest.mark.parametrize('w',[.024,.032,.036])
def test_stock(w):
    parts = [m for _,m in fork(w)]+[next(arm(True))[1]]
    fit(parts,w)
    assert all(m.is_volume and m.body_count==1 for m in parts)
    journal = 24*.055**2*np.sin(np.pi/24)*.16
    assert sum(m.volume for m in parts[:3])==pytest.approx(.45*.3*.36-.33*.3*.16+4*w*w*.06+journal)


def test_parade():
    assert builder('fukui_wagasa') is members
    c = Counter(r for r,m in members())
    assert (c['fork'],c['drift'],c['bamboo'],c['stay'],c['rivet'])==(360,360,360,180,180)
    assert sum(c[r] for r in ('crimson','plum','azure','foil','ivory'))==11520


def test_motion(tmp_path,monkeypatch):
    monkeypatch.setattr(plates,'architecture',lambda:())
    path = tmp_path/'light.glb'
    plates.build(path)
    check(path)


def check(path):
    raw = path.read_bytes()
    end = 20+struct.unpack_from('<I',raw,12)[0]
    doc = json.loads(raw[20:end])
    anim, = doc['animations']
    assert len(anim['channels'])==585
    def data(n):
        acc = doc['accessors'][n]
        view = doc['bufferViews'][acc['bufferView']]
        return np.frombuffer(raw,'<f4',view['byteLength']//4,end+8+view['byteOffset']).reshape(577,-1).astype(float)
    moved = set()
    channels = iter(anim['channels'])
    def track(kind,count):
        ch = next(channels)
        node = doc['nodes'][ch['target']['node']]
        assert ch['target']['path']==kind and len(node['children'])==count
        moved.update(node['children'])
        sampler = anim['samplers'][ch['sampler']]
        np.testing.assert_allclose(data(sampler['input'])[:,0],np.linspace(0,8,577))
        return data(sampler['output'])
    def samples(a):
        return np.concatenate([a,(a[:-1]+a[1:])/2])
    for i,p in enumerate(SITES):
        runner = samples(track('translation',48))
        assert np.ptp(runner[:,1])>2.7
        for j in range(12):
            a = j*np.pi/6
            offset = [np.cos(a),0,np.sin(a)]
            def angles(count):
                q = track('rotation',count)
                np.testing.assert_allclose(np.linalg.norm(q,axis=1),1,atol=1e-7)
                return samples(2*np.arctan2(q[:,:3]@[-np.sin(a),0,np.cos(a)],q[:,3]))
            rib = A-angles(4)
            pivot = samples(track('translation',3))
            np.testing.assert_allclose(pivot,runner+offset,atol=3e-6)
            brace = A+angles(3)
            np.testing.assert_allclose(rib,brace,atol=1e-7)
            assert np.max(abs(pivot[:,1]+5*np.sin(rib)-p[1]))<.0001
        scale = samples(track('scale',768))
        skin = samples(track('translation',768))
        assert np.max(abs(scale[:,0]*(1+5*np.cos(A))-1-5*np.cos(rib)))<.0001
        assert np.max(abs(skin[:,1]+scale[:,1]*(.1-5*np.sin(A))-p[1]-.1+5*np.sin(rib)))<.0001
    assert len(moved)==13500 and moved.isdisjoint(doc['scenes'][0]['nodes'])
