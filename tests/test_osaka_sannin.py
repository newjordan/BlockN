from collections import Counter
from itertools import product
import json
import struct
import numpy as np
import pytest
from core.architecture.osaka_sannin import bent, members, moving, pivots
from core.architecture.timber_monuments import builder
from scripts import osaka_sannin_plates as plates


def fit(parts,rake):
    tie = parts[0]
    for i,s in enumerate((-1,1)):
        post,key = parts[1+2*i:3+2*i]
        for m in (post,tie):
            for x,y,z in product((-.2,.2),(12.18,12.62),(2.6,3.4)):
                assert np.linalg.norm(m.vertices-[x,y,s*z],axis=1).min()<1e-8
        for m,w in ((tie,.2),(key,.72)):
            for x,y in product((-w,w),(12.31,12.49)):
                for z in (s*3.4,s*3.6+x*rake):
                    assert np.linalg.norm(m.vertices-[x,y,z],axis=1).min()<1e-8


@pytest.mark.parametrize('part',range(5))
@pytest.mark.parametrize('axis',range(3))
def test_damage(part,axis):
    parts = [m for r,m in bent()]
    fit(parts,.08)
    parts[part].apply_translation(.04*np.eye(3)[axis])
    with pytest.raises(AssertionError):
        fit(parts,.08)


@pytest.mark.parametrize('rake',[.02,.05,.09])
def test_stock(rake):
    parts = [m for r,m in bent(rake)]
    fit(parts,rake)
    assert all(m.is_volume and m.body_count==1 for m in parts)
    expected = .64*5.2+.4*.44*2.8+2*(.64*17.5-.4*.44*.8)+2*1.04*.18*.2
    assert sum(m.volume for m in parts)==pytest.approx(expected)


def test_theatre():
    assert builder('osaka_sannin') is members
    c = Counter(r for r,m in members())
    assert c['stile']==c['tusk']==20
    assert c['control']==27 and c['seat']==560
    assert c['kawara']>20000


def test_motion(tmp_path,monkeypatch):
    monkeypatch.setattr(plates,'members',moving)
    path = tmp_path/'sannin.glb'
    plates.build(path)
    check(path)


def check(path):
    raw = path.read_bytes()
    end = 20+struct.unpack_from('<I',raw,12)[0]
    doc = json.loads(raw[20:end])
    anim, = doc['animations']
    assert len(anim['channels'])==27
    def data(n):
        acc = doc['accessors'][n]
        view = doc['bufferViews'][acc['bufferView']]
        return np.frombuffer(raw,'<f4',view['byteLength']//4,end+8+view['byteOffset']).reshape(193,-1).astype(float)
    moved = set()
    for i,(ch,(_,p,axis)) in enumerate(zip(anim['channels'],pivots(),strict=True)):
        node = doc['nodes'][ch['target']['node']]
        np.testing.assert_allclose(node['translation'],p)
        assert ch['target']['path']=='rotation' and len(node['children'])==(10 if i%3 else 7)
        moved.update(node['children'])
        sampler = anim['samplers'][ch['sampler']]
        time = data(sampler['input'])[:,0]
        np.testing.assert_allclose(time,np.linspace(0,8,193))
        q = data(sampler['output'])
        theta = 2*np.arctan2(q[:,:3]@axis,q[:,3])
        np.testing.assert_allclose(np.linalg.norm(q,axis=1),1,atol=1e-7)
        t = np.arange(193)/24*np.pi/2-(i//3)*np.pi/4
        if i%3==0:
            np.testing.assert_allclose(theta,.67*np.sin(t),atol=1e-7)
        else:
            np.testing.assert_allclose(theta,.27+(.83 if i%3==1 else -.83)*np.cos(t),atol=1e-7)
            # Outer corner of each hand stays inside the 5.2 m clear bay.
            assert (.75+1.73*np.cos(theta)+.19*np.abs(np.sin(theta))).max()<2.6
    assert len(moved)==243
