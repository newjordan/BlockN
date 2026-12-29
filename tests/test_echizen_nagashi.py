from collections import Counter
from itertools import product
import json
import struct
import numpy as np
import pytest
from core.architecture.echizen_nagashi import members, moving, corner, SITES
from core.architecture.timber_monuments import builder
from scripts import echizen_nagashi_plates as plates


def fit(parts,draft):
    def at(m,p):
        assert np.linalg.norm(m.vertices-p,axis=1).min()<1e-8
    end,side,heel,toe = parts
    for y,z in product((.35,1.05),(1.26,1.44)):
        for x in (1.8,2.1):
            for m in (side,end):
                at(m,[x,y,z])
    for x,y,z in product((2.1,2.34),(.35,1.05),(1.30,1.40)):
        at(side,[x,y,z])
    for y,z in product((.16,1.24),(1.30,1.40)):
        for m,x in [(heel,2.1),(toe,2.34)]:
            at(m,[x,y,z])
            at(m,[2.22+draft*(y-.7),y,z])


@pytest.mark.parametrize('axis',range(3))
@pytest.mark.parametrize('part',range(4))
def test_damage(axis,part):
    parts = [m for r,m in corner()]
    fit(parts,.1)
    parts[part].apply_translation(.04*np.eye(3)[axis])
    with pytest.raises(AssertionError):
        fit(parts,.1)


@pytest.mark.parametrize('draft',[.06,.1,.16])
def test_stock(draft):
    parts = [m for r,m in corner(draft)]
    fit(parts,draft)
    assert all(m.is_volume and m.body_count==1 for m in parts)
    assert sum(m.volume for m in parts)==pytest.approx(
        .3*1.4*(1.7+1.8)+.18*.42*.7+.10*.24*(1.08-.7))


def test_court():
    assert builder('echizen_nagashi') is members
    c = Counter(r for r,m in members())
    assert (c['mast'],c['grip'],c['reed'],c['toe'],c['heel'])==(30,24,3552,96,96)
    assert c['paper']+c['sun']+c['indigo']==8640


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
    for i,(x,z) in enumerate(SITES):
        tr,rot = anim['channels'][2*i:2*i+2]
        node = tr['target']['node']
        assert rot['target']==dict(node=node,path='rotation')
        assert tr['target']['path']=='translation'
        moved.update(doc['nodes'][node]['children'])
        trans,spin = [anim['samplers'][c['sampler']] for c in (tr,rot)]
        assert trans['input']==spin['input']
        np.testing.assert_allclose(data(trans['input'])[:,0],np.linspace(0,8,193))
        u,v,w = data(trans['output']).T
        q = data(spin['output'])
        np.testing.assert_allclose(np.linalg.norm(q,axis=1),1,atol=1e-7)
        assert not q[:,1:3].any()
        a = 2*np.arctan2(q[:,0],q[:,3])
        assert a[24]==pytest.approx((-1)**i*.33)
        # Entire mould fits inside a vertical cylinder swept around its X axis.
        assert max(abs(u-x))+1.44<1.8
        assert max(abs(w-z))+np.hypot(.84,.08)<1.2
        assert min(v)-.08-.84*max(abs(np.sin(a)))>.18
        assert v[48]+.08<1.29<1.58<v[0]-.08
    assert len(moved)==4272 and moved.isdisjoint(doc['scenes'][0]['nodes'])
