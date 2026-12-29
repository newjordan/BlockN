from collections import Counter
from itertools import product
import json
import struct
import numpy as np
import pytest
from core.architecture.kochi_hibiki import lock, members, moving, pivots, gate
from core.architecture.timber_monuments import builder
from scripts import kochi_hibiki_plates as plates


def fit(parts,w):
    sole,post,*pegs = parts
    def has(m,x,y,z):
        assert np.linalg.norm(m.vertices-[x,y,z],axis=1).min()<1e-8
    for x,y,z in product((-.46,.46),(12,13.2),(-.31,.31)):
        for m in (sole,post):
            has(m,x,y,z)
    for c,a,s,peg in zip((-.21,.21),(12.4,12.8),(1,-1),pegs):
        for m,d in ((sole,.7),(post,.31),(peg,.98)):
            for x,y,z in product((c-w,c+w),(a-.1,a+.1),(-d,d)):
                has(m,x,y+s*.12*z,z)


@pytest.mark.parametrize('part',range(4))
@pytest.mark.parametrize('axis',range(3))
def test_damage(part,axis):
    parts = [m for r,m in lock()]
    fit(parts,.09)
    parts[part].apply_translation(.04*np.eye(3)[axis])
    with pytest.raises(AssertionError):
        fit(parts,.09)


@pytest.mark.parametrize('w',[.06,.09,.1])
def test_stock(w):
    parts = [m for r,m in lock(w)]
    fit(parts,w)
    assert all(m.is_volume and m.body_count==1 for m in parts)
    assert sum(m.volume for m in parts)==pytest.approx(
        2.8*1.2*1.4+1.2**2+.92*.62*.22+4*w*.2*.56)


def test_parade():
    assert builder('kochi_hibiki') is members
    c = Counter(r for r,m in members())
    assert (c['drift'],c['soundboard'],c['shoe'])==(48,18,108)
    assert c['kawara']>=9720


def test_sweep():
    pin = dict(gate())['pin']
    hub,blade,shoe = list(moving())[:3]
    _,p,_ = next(pivots())
    assert np.linalg.norm(pin.vertices[:,1:]-[10,.54],axis=1).max()<.12*np.cos(np.pi/48)
    angles = np.linspace(0,.88,301)
    for role,m in (hub,blade,shoe):
        _,y,z = (m.vertices-p).T
        gap = .36-np.outer(np.cos(angles),z)-np.outer(np.sin(angles),y)
        assert gap.min()>=-1e-9
        if role=='shoe':
            assert abs(gap[0].min())<1e-9 and gap[1:].min()>0


def test_motion(tmp_path,monkeypatch):
    monkeypatch.setattr(plates,'members',moving)
    path = tmp_path/'light.glb'
    plates.build(path)
    check(path)


def check(path):
    raw = path.read_bytes()
    end = 20+struct.unpack_from('<I',raw,12)[0]
    doc = json.loads(raw[20:end])
    anim, = doc['animations']
    assert len(anim['channels'])==108
    def data(n):
        acc = doc['accessors'][n]
        view = doc['bufferViews'][acc['bufferView']]
        return np.frombuffer(raw,'<f4',view['byteLength']//4,end+8+view['byteOffset']).reshape(193,-1).astype(float)
    moved = set()
    for i,(ch,(_,p,axis)) in enumerate(zip(anim['channels'],pivots(),strict=True)):
        node = doc['nodes'][ch['target']['node']]
        np.testing.assert_allclose(node['translation'],p)
        assert ch['target']['path']=='rotation' and len(node['children'])==3
        moved.update(node['children'])
        sampler = anim['samplers'][ch['sampler']]
        time = data(sampler['input'])[:,0]
        np.testing.assert_allclose(time,np.linspace(0,8,193))
        q = data(sampler['output'])
        np.testing.assert_allclose(np.linalg.norm(q,axis=1),1,atol=1e-7)
        assert not q[:,1:3].any()
        theta = 2*np.arctan2(axis[0]*q[:,0],q[:,3])
        np.testing.assert_allclose(theta,.88*np.maximum(0,np.sin(time*np.pi/2)**2-.12)*np.sin(time*np.pi+i*np.pi/23)**2,atol=1e-6)
        assert theta.min()==0 and theta.max()>.2
    assert len(moved)==324 and moved.isdisjoint(doc['scenes'][0]['nodes'])
