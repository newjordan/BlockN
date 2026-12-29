import json
import struct
from itertools import product
import numpy as np
import pytest
from core.architecture.sakai_hakari import BAYS, TREE, fulcrum, members, moving
from core.architecture.timber_monuments import builder
from scripts import sakai_hakari_plates as plates


def fit(parts,w):
    def at(m,p):
        assert np.linalg.norm(m.vertices-p,axis=1).min()<1e-8
    left,right,knife,shoe,beam,pin = parts
    for a,b,c in product((-1,1),repeat=3):
        at(left,[0,0,c*.42])
        at(right,[0,0,c*.42])
        at(knife,[0,0,c*.35])
        at(knife,[a*.32,.4,c*.35])
        at(shoe,[a*.32,.4,c*.35])
        at(shoe,[a*w,.7+b*w,c*.12])
        at(beam,[a*w,.7+b*w,c*.26])
        at(pin,[a*w,.7+b*w,c*.38])


@pytest.mark.parametrize('part,axis',list(product(range(6),range(3))))
def test_damage(part,axis):
    parts = [m for r,m in fulcrum()]
    fit(parts,.05)
    parts[part].apply_translation(np.eye(3)[axis]*.035)
    with pytest.raises(AssertionError):
        fit(parts,.05)


@pytest.mark.parametrize('w',[.035,.05,.06])
def test_stock(w):
    parts = [m for r,m in fulcrum(w)]
    fit(parts,w)
    assert all(m.is_volume and m.body_count==1 for m in parts)
    assert sum(m.volume for m in parts[3:])==pytest.approx(
        .64*.16*.7+.28*.1*.24+7.2*.38*.52+.24*(2*w)**2)


def test_export(tmp_path,monkeypatch):
    assert builder('sakai_hakari') is members
    monkeypatch.setattr(plates,'members',moving)
    path = tmp_path/'trial.glb'
    plates.build(path)
    check(path)


def check(path):
    raw = path.read_bytes()
    end = 20+struct.unpack_from('<I',raw,12)[0]
    doc = json.loads(raw[20:end])
    anim, = doc['animations']
    assert len(anim['channels'])==84
    def data(n):
        view = doc['bufferViews'][doc['accessors'][n]['bufferView']]
        return np.frombuffer(raw,'<f4',view['byteLength']//4,end+8+view['byteOffset']).reshape(241,-1)
    moved = set()
    for j,c in enumerate(anim['channels']):
        i,k = divmod(j,7)
        p,x,y = TREE[k]
        idx = c['target']['node']
        node = doc['nodes'][idx]
        assert c['target']['path']=='rotation'
        assert node['translation']==([x,y,0] if k else list(BAYS[i]))
        if not k:
            assert idx in doc['scenes'][0]['nodes']
            angles,heights,nodes = [],[],[]
        else:
            assert idx in nodes[p]['children']
        nodes.append(node)
        moved.update(n for n in node['children'] if 'mesh' in doc['nodes'][n])
        s = anim['samplers'][c['sampler']]
        np.testing.assert_allclose(data(s['input'])[:,0],np.linspace(0,10,241))
        q = data(s['output'])
        assert not q[:,:2].any()
        np.testing.assert_allclose(np.linalg.norm(q,axis=1),1,atol=1e-6)
        a = 2*np.arctan2(q[:,2],q[:,3])+(angles[p] if k else 0)
        angles.append(a)
        heights.append(heights[p]+x*np.sin(angles[p])+y*np.cos(angles[p]) if k else 6)
        if k<3:
            limit = 13 if k else 10
            np.testing.assert_allclose(np.rad2deg([a.min(),a.max()]),[-limit,limit],atol=1e-5)
        else:
            np.testing.assert_allclose(a,0,atol=2e-7)
            assert heights[k].min()-2.52>1.2
    assert len(moved)==len(list(moving())) and moved.isdisjoint(doc['scenes'][0]['nodes'])
    print(len(moved),'moving solids')
