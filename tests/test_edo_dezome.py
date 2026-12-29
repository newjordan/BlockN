import json
import struct
from itertools import product
import numpy as np
import pytest
from core.architecture.edo_dezome import bearing, drum, members, PIVOTS
from core.architecture.timber_monuments import builder
from scripts import edo_dezome_plates as plates


def fit(parts,f):
    for i,m in enumerate(parts):
        sign = (-1)**(i+1)
        center = [sign*.36,0,0] if i<2 else [0,0,sign*.52]
        np.testing.assert_allclose(m.bounds.mean(0),center,atol=1e-10)
        x,y,z = m.vertices.T
        np.testing.assert_allclose(abs(y),.35)
        if i<2:
            bore = np.hypot(x,z)<.28
            assert bore.sum()==74
            np.testing.assert_allclose(np.hypot(x[bore],z[bore]),.256)
        shoulder = (abs(x)<=.2)&(abs(z)>.35)&(abs(z)<.7)
        np.testing.assert_allclose(abs(abs(z[shoulder])-.52),.07+f*abs(x[shoulder])/.2)


@pytest.mark.parametrize('i,d',list(product(range(4),range(3))))
def test_damage(i,d):
    parts = [m for _,m in bearing()]
    fit(parts,.05)
    parts[i].apply_translation(.03*np.eye(3)[d])
    with pytest.raises(AssertionError):
        fit(parts,.05)


@pytest.mark.parametrize('f',[.03,.05,.075])
def test_stock(f):
    parts = [m for _,m in bearing(f)]
    fit(parts,f)
    assert all(m.is_volume for m in parts)
    angles = np.arctan(np.arange(-9,10)/9)
    void = 2*.256**2*np.sin(np.diff(angles)).sum()
    assert sum(m.volume for m in parts)==pytest.approx(.7*(1.44**2-void))
    assert .256*np.cos(np.diff(angles).max()/2)>.25


def test_sweep():
    low,high = [np.vstack([m.vertices for _,m in drum(k)]) for k in range(2)]
    assert low[:,1].max()<5+high[:,1].min()
    for v in (low,high):
        assert np.hypot(v[:,0],v[:,2]).max()<5
    for j,(x,h,z) in enumerate(PIVOTS[::2]):
        assert all(np.hypot(x-a,z-b)>=10 for a,_,b in PIVOTS[:2*j])


def check(path):
    raw = path.read_bytes()
    end = 20+struct.unpack_from('<I',raw,12)[0]
    doc = json.loads(raw[20:end])
    anim, = doc['animations']
    assert len(anim['channels'])==26
    def data(n):
        acc = doc['accessors'][n]
        view = doc['bufferViews'][acc['bufferView']]
        return np.frombuffer(raw,'<f4',view['byteLength']//4,end+8+view['byteOffset']).reshape(acc['count'],-1).astype(float)
    roots = doc['scenes'][0]['nodes']
    moved = set()
    for j,c in enumerate(anim['channels']):
        idx = c['target']['node']
        node = doc['nodes'][idx]
        assert idx in roots and node['translation']==list(PIVOTS[j])
        assert len(node['children'])==(513,518)[j%2] and c['target']['path']=='rotation'
        moved.update(node['children'])
        sampler = anim['samplers'][c['sampler']]
        t = np.arange(721)/60
        np.testing.assert_allclose(data(sampler['input']).ravel(),t)
        q = data(sampler['output'])
        assert not q[:,[0,2]].any()
        np.testing.assert_allclose(np.linalg.norm(q,axis=1),1,atol=1e-7)
        angle = np.unwrap(2*np.arctan2(q[:,1],q[:,3]))
        phase = t*np.pi/6
        np.testing.assert_allclose(angle,(-1)**j*((2+j%2)*phase+.54*np.sin(phase+j//2)),atol=2e-7)
    assert len(moved)==13403 and moved.isdisjoint(roots)


def test_animation(tmp_path,monkeypatch):
    assert builder('edo_dezome') is members
    from core.architecture.edo_dezome import moving
    monkeypatch.setattr(plates,'members',moving)
    path = tmp_path/'trial.glb'
    plates.build(path)
    check(path)
