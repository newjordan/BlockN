from collections import Counter
from itertools import product
import json
import struct
import numpy as np
import pytest
from core.architecture.takayama_tsurugi import guide, members, moving, SITES
from core.architecture.timber_monuments import builder
from scripts import takayama_tsurugi_plates as plates


def fit(parts,d):
    cap,post,cross,fore = parts
    def has(m,p):
        assert np.linalg.norm(m.vertices-p,axis=1).min()<1e-8
    for m,xs,zs in [(cap,(-.38,.38),(-.38,.38)),(post,(-.2,.2),(-.2,.2)),
                    (cross,(-.52,.38),()),(fore,(),(-.55,.55))]:
        for x,z in product(xs,(-.07,.07)):
            has(m,[x,5.12,z])
            has(m,[x,5.25-d*x,z])
        for x,z in product((-.07,.07),zs):
            has(m,[x,5.39,z])
            has(m,[x,5.52-d*z,z])
    for x,y,z in product((.56,.94),(5,5.7),(-.19,.19)):
        has(cap,[x,y,z])


@pytest.mark.parametrize('part',range(4))
@pytest.mark.parametrize('axis',range(3))
def test_damage(part,axis):
    parts = [m for r,m in guide()]
    fit(parts,.05)
    parts[part].apply_translation(.04*np.eye(3)[axis])
    with pytest.raises(AssertionError):
        fit(parts,.05)


@pytest.mark.parametrize('d',[.02,.05,.08])
def test_stock(d):
    parts = [m for r,m in guide(d)]
    fit(parts,d)
    assert all(m.is_volume and m.body_count==1 for m in parts)
    stock = .76**2*3+(1.5*.76-.38**2)*.7+.4**2*.12
    assert sum(m.volume for m in parts)==pytest.approx(stock+.14*.14*(.13+.45*d)+.14*.34*.13)


def test_court():
    assert builder('takayama_tsurugi') is members
    c = Counter(r for r,m in members())
    assert (c['guidestock'],c['runner'],c['wheel'],c['blade'])==(48,48,48,12)


def test_motion(tmp_path,monkeypatch):
    monkeypatch.setattr(plates,'members',moving)
    path = tmp_path/'dance.glb'
    plates.build(path)
    check(path)


def check(path):
    raw = path.read_bytes()
    end = 20+struct.unpack_from('<I',raw,12)[0]
    doc = json.loads(raw[20:end])
    anim, = doc['animations']
    assert len(anim['channels'])==24
    def data(n):
        acc = doc['accessors'][n]
        view = doc['bufferViews'][acc['bufferView']]
        return np.frombuffer(raw,'<f4',view['byteLength']//4,end+8+view['byteOffset']).reshape(289,-1).astype(float)
    moved = set()
    nodes = doc['nodes']
    for i,(x,z) in enumerate(SITES):
        for j in range(2):
            ch = anim['channels'][2*i+j]
            n = ch['target']['node']
            sampler = anim['samplers'][ch['sampler']]
            t = data(sampler['input'])[:,0]
            np.testing.assert_allclose(t,np.linspace(0,12,289))
            values = data(sampler['output'])
            children = nodes[n]['children']
            if j==0:
                parent = n
                assert ch['target']['path']=='translation'
                assert np.all(values[:,0]==x) and np.all(values[:,2]==z)
                h = values[:,1]
                assert h.min()==0 and h.max()==pytest.approx(2.8)
                assert (2+h<5).all() and (6+h>5.7).all()
                assert len(children)==1113
                moved.update(children[:-1])
            else:
                assert nodes[parent]['children'][-1]==n and len(children)==30
                assert ch['target']['path']=='rotation'
                np.testing.assert_allclose(np.linalg.norm(values,axis=1),1,atol=1e-7)
                angle = 2*np.unwrap(np.arctan2(values[:,1],values[:,3]))
                assert angle[-1]==pytest.approx((-1)**i*2*np.pi)
                assert np.all(h[:-1][abs(np.diff(angle))>1e-6]>2.799)
                moved.update(children)
    assert len(moved)==12*1142
    assert moved.isdisjoint(doc['scenes'][0]['nodes'])
