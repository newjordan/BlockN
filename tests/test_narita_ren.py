from collections import Counter
from itertools import product
import json
import struct
import numpy as np
import pytest
from core.architecture.narita_ren import lock, members, moving, pivots, drum
from core.architecture.timber_monuments import builder
from scripts import narita_ren_plates as plates


def fit(parts,w):
    sole,post,*pegs = parts
    def has(m,x,y,z):
        assert np.linalg.norm(m.vertices-[x,y,z],axis=1).min()<1e-8
    for x,y,z in product((-.42,-.16,.16,.42),(7,8),(-.29,.29)):
        for m in (sole,post):
            has(m,x,y,z)
    for c,peg in zip((-.29,.29),pegs,strict=True):
        for m,d in ((sole,.6),(post,.29),(peg,.85),(peg,.29)):
            for x,y,z in product((c-.08,c+.08),(7.42,7.62),(-d,d)):
                has(m,x,y-(w if d==.29 else 0),z)


@pytest.mark.parametrize('part',range(4))
@pytest.mark.parametrize('axis',range(3))
def test_damage(part,axis):
    parts = [m for r,m in lock()]
    fit(parts,.012)
    parts[part].apply_translation(.04*np.eye(3)[axis])
    with pytest.raises(AssertionError):
        fit(parts,.012)


@pytest.mark.parametrize('w',[.008,.012,.016])
def test_stock(w):
    parts = [m for r,m in lock(w)]
    fit(parts,w)
    assert all(m.is_volume and m.body_count==1 for m in parts)
    assert sum(m.volume for m in parts)==pytest.approx(
        2.4*1.2+1.04**2+2*.16*.2*.5)


def test_parade():
    assert builder('narita_ren') is members
    c = Counter(r for r,m in members())
    assert (c['peg'],c['stave'],c['hide'],c['mallet'],c['ascent'])==(144,1152,48,48,120)
    assert c['kawara']>=12000


def test_sweep():
    pin = dict(drum(0))['pin']
    _,p,_ = next(pivots())
    assert np.linalg.norm(pin.vertices[:,1:]-[1.1,-1.94],axis=1).max()<.12*np.cos(np.pi/48)
    angles = np.linspace(0,.95,301)
    for role,m in list(moving())[:3]:
        _,y,z = (m.vertices-p).T
        gap = .34-np.outer(np.cos(angles),z)+np.outer(np.sin(angles),y)
        assert gap.min()>=-1e-9
        if role=='mallet':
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
    assert len(anim['channels'])==48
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
        np.testing.assert_allclose(theta,.95*np.minimum(1,3*np.minimum(time,8-time))*np.sin(np.pi*(time-i//8/6+i%2/2))**2,atol=1e-6)
        assert theta.min()==0 and theta.max()>.2
    assert len(moved)==144 and moved.isdisjoint(doc['scenes'][0]['nodes'])
