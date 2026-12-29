import json
import struct
from itertools import product
from collections import Counter
import numpy as np
import pytest
from core.architecture.sendai_ori import scarf, members, DROPS, ribbons
from core.architecture.timber_monuments import builder
from scripts import sendai_ori_plates as plates


def fit(parts,w):
    def has(m,p):
        assert np.linalg.norm(m.vertices-p,axis=1).min()<1e-8
    for m in parts[:2]:
        for x,h,z in product((-2,2),(16.35,16.85),(-.5,.5)):
            has(m,[x,h,z])
    for x,pin in zip((-1,1),parts[2:]):
        for u,z in product((x-w,x+w),(-w,w)):
            for m,h in zip([parts[0],parts[1],pin,pin],[16,17.2,15.8,17.4]):
                has(m,[u,h,z])


@pytest.mark.parametrize('part',range(4))
@pytest.mark.parametrize('axis',range(3))
def test_damage(part,axis):
    parts = [m for r,m in scarf()]
    fit(parts,.13)
    parts[part].apply_translation(np.eye(3)[axis]*.04)
    with pytest.raises(AssertionError):
        fit(parts,.13)


@pytest.mark.parametrize('w',[.09,.13,.2])
def test_stock(w):
    parts = [m for r,m in scarf(w)]
    fit(parts,w)
    assert all(m.is_volume and m.body_count==1 for m in parts)
    assert sum(m.volume for m in parts)==pytest.approx(32*1.2+.8*(2*w)**2)


def test_nave():
    assert builder('sendai_ori') is members
    c = Counter(r for r,m in members())
    assert (c['drift'],c['chord'],c['spine'],c['kawara'])==(34,170,510,6912)


def test_motion(tmp_path,monkeypatch):
    monkeypatch.setattr(plates,'members',ribbons)
    path = tmp_path/'wave.glb'
    plates.build(path)
    check(path)


def check(path):
    raw = path.read_bytes()
    end = 20+struct.unpack_from('<I',raw,12)[0]
    doc = json.loads(raw[20:end])
    anim, = doc['animations']
    assert len(anim['channels'])==510
    def data(n):
        acc = doc['accessors'][n]
        view = doc['bufferViews'][acc['bufferView']]
        return np.frombuffer(raw,'<f4',view['byteLength']//4,end+8+view['byteOffset']).reshape(289,-1)
    moved = set()
    roots = set(doc['scenes'][0]['nodes'])
    for i,ch in enumerate(anim['channels']):
        idx = ch['target']['node']
        node = doc['nodes'][idx]
        x,z = DROPS[i//6]
        j = i%6
        assert idx in (prev['children'] if j else roots)
        prev = node
        assert len(node['children'])==25+(j<5)
        moved.update(node['children'][:25])
        np.testing.assert_allclose(node['translation'],[0,-1.6,0] if j else [x,14,z])
        sampler = anim['samplers'][ch['sampler']]
        time = data(sampler['input'])[:,0].astype(float)
        np.testing.assert_allclose(time,np.linspace(0,12,289))
        q = data(sampler['output'])
        np.testing.assert_allclose(q[0],node['rotation'],atol=1e-7)
        np.testing.assert_allclose(np.linalg.norm(q,axis=1),1,atol=1e-7)
        angle = 2*np.arctan2(q[:,0],q[:,3])
        np.testing.assert_allclose(angle,.11*np.sin(time*np.pi/3-z*np.pi/48+x*.1-j*np.pi/3),atol=1e-7)
        if not j:
            total = offset = 0
        total = total+angle
        offset = offset+1.6*np.sin(total)
        assert abs(offset).max()+1<3
    assert len(moved)==12750 and not roots.intersection(moved)
