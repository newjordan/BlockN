import json
import struct
from collections import Counter
from itertools import product
import numpy as np
import pytest
from core.architecture.sendai_kaze import lock, members, bay, cascade, pivot
from core.architecture.timber_monuments import builder
from scripts import sendai_kaze_plates as plates


def fit(parts,t):
    post,beam,key = parts
    for x,s,z in product([-.37,.37],[-1,1],[-.35,.35]):
        for m in post,beam:
            assert np.linalg.norm(m.vertices-[x,22 if s<0 else 23,z],axis=1).min()<1e-8
        assert np.linalg.norm(post.vertices-[x,23 if s<0 else 23.35-t*x,.15*np.sign(z)],axis=1).min()<1e-8
    for x,z in product([-1,1],[-.15,.15]):
        for y in (23,23.35-t*x):
            assert np.linalg.norm(key.vertices-[x,y,z],axis=1).min()<1e-8


@pytest.mark.parametrize('part',range(3))
@pytest.mark.parametrize('axis',range(3))
def test_damage(part,axis):
    parts = [m for r,m in lock()]
    fit(parts,.12)
    parts[part].apply_translation(.03*np.eye(3)[axis])
    with pytest.raises(AssertionError):
        fit(parts,.12)


@pytest.mark.parametrize('t',[.06,.12,.21])
def test_stock(t):
    parts = [m for r,m in lock(t)]
    fit(parts,t)
    assert all(m.is_volume and m.body_count==1 for m in parts)
    assert sum(m.volume for m in parts)==pytest.approx(21.4*1.24**2+13*1.24+.7*.74*.7+1.26*.35*.3)


def test_bay():
    assert builder('sendai_kaze') is members
    counts = Counter(r for r,m in bay())
    assert counts['seat']==20 and counts['kawara']==1920 and counts['key']==4
    for r,m in cascade(0):
        if r=='axle':
            assert np.linalg.norm(m.vertices[:,1:],axis=1).max()<.25*np.cos(np.pi/24)
        else:
            # Inverse-rotate adjacent pivots into this frame: same phase per bay.
            assert abs(m.vertices[:,2]).max()<2*np.cos(.09)
            assert abs(m.vertices[:,0]).max()<2.08
            assert np.linalg.norm(m.vertices[:,1:],axis=1).max()<15


def test_motion(tmp_path,monkeypatch):
    monkeypatch.setattr(plates,'BAYS',[-48,-36])
    monkeypatch.setattr(plates,'members',lambda: (item for x in plates.BAYS for z in plates.LANES
                       for item in plates_local(x,z)))
    path = tmp_path/'wind.glb'
    plates.build(path)
    check(path)


def plates_local(x,z):
    for r,m in cascade(0):
        yield r,m.apply_translation(pivot(x,z))


def check(path):
    raw = path.read_bytes()
    end = 20+struct.unpack_from('<I',raw,12)[0]
    doc = json.loads(raw[20:end])
    anim, = doc['animations']
    assert len(anim['channels'])==5*len(plates.BAYS)
    for i,ch in enumerate(anim['channels']):
        node = doc['nodes'][ch['target']['node']]
        assert len(node['children'])==386
        assert node['translation']==pivot(plates.BAYS[i//5],plates.LANES[i%5])
        assert ch['target']['path']=='rotation' and ch['sampler']==i//5
        acc = doc['accessors'][anim['samplers'][ch['sampler']]['output']]
        view = doc['bufferViews'][acc['bufferView']]
        q = np.frombuffer(raw,'<f4',view['byteLength']//4,end+8+view['byteOffset']).reshape(577,4)
        assert not q[:,1:3].any() and np.allclose(np.linalg.norm(q,axis=1),1)
        assert np.allclose(q[[0,-1]],[0,0,0,1])
        assert q[144,0]==pytest.approx(np.sin(.045*np.sin(i//5*np.pi/4)),abs=1e-7)
        assert .04<abs(q[:,0]).max()<.0451
