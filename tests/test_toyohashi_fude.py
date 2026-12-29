from collections import Counter
import json
import struct
import numpy as np
import pytest
from core.architecture.toyohashi_fude import stock, members, moving, rotor, pivots
from core.architecture.timber_monuments import builder
from scripts import toyohashi_fude_plates as plates


def fit(parts,w):
    cap,right,bed,left = parts
    for s,key in ((1,right),(-1,left)):
        for t,half in ((1,cap),(-1,bed)):
            for m,d in ((key,.39),(half,.25)):
                for x in (-d,d):
                    for y,r in ((.13,w),(.13,.13),(.22,.13)):
                        for z in (-r,r):
                            assert np.linalg.norm(m.vertices-[x,t*y,s*.45+z],axis=1).min()<1e-8


@pytest.mark.parametrize('part',range(4))
@pytest.mark.parametrize('axis',range(3))
def test_damage(part,axis):
    parts = [m for r,m in stock()]
    fit(parts,.05)
    parts[part].apply_translation(.04*np.eye(3)[axis])
    with pytest.raises(AssertionError):
        fit(parts,.05)


@pytest.mark.parametrize('w',[.03,.05,.08])
def test_stock(w):
    parts = [m for r,m in stock(w)]
    fit(parts,w)
    assert all(m.is_volume and m.body_count==1 for m in parts)
    bore = 24*.205**2*np.sin(np.pi/24)
    assert sum(m.volume for m in parts)==pytest.approx(.5*(1.38*.72-bore)+2*.28*(.26*2*w+.18*.26))


def test_guild():
    assert builder('toyohashi_fude') is members
    c = Counter(r for r,m in members())
    assert c['pillow']==c['bonnet']==96 and c['dog']==192
    assert c['barrel']==48 and c['tine']==48*132 and c['bamboo']==420


def clearance(pair):
    ranks = []
    for parts in pair:
        teeth = [m for r,m in parts if r in ('gilt','tine')]
        radius = max(np.linalg.norm(m.vertices[:,1:],axis=1).max() for m in teeth)
        assert radius+.58<1.56<2*radius
        assert .2<.205*np.cos(np.pi/48)
        ranks.append(np.array([m.bounds[:,0] for m in teeth]))
    a,b = ranks
    assert np.maximum(a[:,None,0]-b[:,1],b[:,0]-a[:,None,1]).min()==pytest.approx(.032)


def test_mesh_damage():
    pair = [list(rotor(s)) for s in (-1,1)]
    clearance(pair)
    pair[0][-1][1].apply_translation([.08,0,0])
    with pytest.raises(AssertionError):
        clearance(pair)


def test_motion(tmp_path,monkeypatch):
    monkeypatch.setattr(plates,'members',moving)
    path = tmp_path/'comb.glb'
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
        assert ch['target']['path']=='rotation' and len(node['children'])==148
        moved.update(node['children'])
        sampler = anim['samplers'][ch['sampler']]
        time = data(sampler['input'])[:,0]
        np.testing.assert_allclose(time,np.linspace(0,8,193))
        q = data(sampler['output'])
        np.testing.assert_allclose(np.linalg.norm(q,axis=1),1,atol=1e-7)
        theta = 2*np.unwrap(np.arctan2(q[:,0],q[:,3]))
        assert np.all(np.diff(theta)*axis[0]>0)
        assert abs(theta[-1]-theta[0])==pytest.approx(8*np.pi)
        if i%2:
            np.testing.assert_allclose(theta,-previous,atol=1e-6)
        previous = theta
    assert len(moved)==7104
