from collections import Counter
from itertools import product
import json
import struct
import numpy as np
import pytest
from core.architecture.tsugaru_ogi import foot, members, moving, pivots, cart, fan
from core.architecture.timber_monuments import builder
from scripts import tsugaru_ogi_plates as plates


def fit(parts,w):
    sole,post,*pegs = parts
    def has(m,x,y,z):
        assert np.linalg.norm(m.vertices-[x,y,z],axis=1).min()<1e-8
    for x,y,z in product((-.6,-.18,.18,.6),(2,2.64),(-.24,.24)):
        for m in (sole,post):
            has(m,x,y,z)
    for c,peg in zip((-.39,.39),pegs):
        for m,d in ((sole,.48),(post,.24),(peg,.64)):
            for x,y,z in product((c-w,c+w),(2.24,2.4),(-d,d)):
                has(m,x,y,z)


@pytest.mark.parametrize('part',range(4))
@pytest.mark.parametrize('axis',range(3))
def test_damage(part,axis):
    parts = [m for r,m in foot()]
    fit(parts,.08)
    parts[part].apply_translation(.04*np.eye(3)[axis])
    with pytest.raises(AssertionError):
        fit(parts,.08)


@pytest.mark.parametrize('w',[.06,.08,.1])
def test_stock(w):
    parts = [m for r,m in foot(w)]
    fit(parts,w)
    assert all(m.is_volume and m.body_count==1 for m in parts)
    assert sum(m.volume for m in parts)==pytest.approx(3*.64*.96+1.44*1.64*.66+4*w*.16*.32)


def test_parade():
    assert builder('tsugaru_ogi') is members
    c = Counter(r for r,m in members())
    assert (c['standard'],c['peg'],c['bearing'],c['wheel'])==(18,36,18,36)
    assert c['hoop']==1728 and c['splint']==675
    assert sum(c[r] for r in ('sea','foam','paper','sun','indigo','gold'))==13824


def test_running_fit():
    case = dict(cart())['bearing']
    rotor = dict(fan())['journal']
    def radii(m):
        return np.linalg.norm(m.vertices[:,:2]-[0,5],axis=1)
    assert radii(case).min()*np.cos(np.pi/48)>radii(rotor).max()
    assert rotor.bounds[0,2]<case.bounds[0,2]<case.bounds[1,2]<rotor.bounds[1,2]
    assert max(radii(m).max() for r,m in fan())<11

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
    assert len(anim['channels'])==9
    def data(n):
        acc = doc['accessors'][n]
        view = doc['bufferViews'][acc['bufferView']]
        return np.frombuffer(raw,'<f4',view['byteLength']//4,end+8+view['byteOffset']).reshape(193,-1).astype(float)
    moved = set()
    for i,(ch,(_,p,axis)) in enumerate(zip(anim['channels'],pivots(),strict=True)):
        node = doc['nodes'][ch['target']['node']]
        np.testing.assert_allclose(node['translation'],p)
        assert ch['target']['path']=='rotation' and len(node['children'])==1807
        moved.update(node['children'])
        sampler = anim['samplers'][ch['sampler']]
        time = data(sampler['input'])[:,0]
        np.testing.assert_allclose(time,np.linspace(0,8,193))
        q = data(sampler['output'])
        np.testing.assert_allclose(np.linalg.norm(q,axis=1),1,atol=1e-7)
        assert not q[:,:2].any()
        theta = 2*np.arctan2(q[:,2],q[:,3])
        np.testing.assert_allclose(theta,.36*np.sin(time*np.pi/2)*np.cos(time*np.pi/4-i*np.pi/3),atol=1e-6)
        assert theta.min()<-.2 and theta.max()>.2
    assert len(moved)==16263 and moved.isdisjoint(doc['scenes'][0]['nodes'])
