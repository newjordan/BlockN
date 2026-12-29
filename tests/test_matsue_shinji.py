import json
import struct
from itertools import product
import numpy as np
import pytest
from core.architecture.matsue_shinji import STARTS, SPAN, hinge, members, moving
from core.architecture.timber_monuments import builder
from scripts import matsue_shinji_plates as plates


def fit(parts,w):
    def at(m,p):
        assert np.linalg.norm(m.vertices-p,axis=1).min()<1e-8
    eye,tongue,stile,drift = parts
    for a,b,c in product((-1,1),repeat=3):
        at(eye,[a*.13,b*.38,c*.13])
        at(tongue,[.13 if a<0 else .69,b*.15,c*.055])
        at(stile,[.33 if a<0 else .56,b*.15,c*.055])
        at(tongue,[.6+a*w,b*.15,c*w])
        at(drift,[.6+a*w,b*.26,c*w])
    assert np.linalg.norm(eye.vertices[:,::2],axis=1).min()*np.cos(np.pi/48)>.077


@pytest.mark.parametrize('part,axis',list(product(range(4),range(3))))
def test_damage(part,axis):
    parts = [m for r,m in hinge()]
    fit(parts,.032)
    parts[part].apply_translation(np.eye(3)[axis]*.035)
    with pytest.raises(AssertionError):
        fit(parts,.032)


@pytest.mark.parametrize('w',[.024,.032,.038])
def test_stock(w):
    parts = [m for r,m in hinge(w)]
    fit(parts,w)
    assert all(m.is_volume and m.body_count==1 for m in parts)
    assert sum(m.volume for m in parts[1:])==pytest.approx(
        .23*.8*.2+(.56-.23)*.3*.11+.22*(2*w)**2)


def test_export(tmp_path,monkeypatch):
    assert builder('matsue_shinji') is members
    monkeypatch.setattr(plates,'members',moving)
    path = tmp_path/'trial.glb'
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
        return np.frombuffer(raw,'<f4',view['byteLength']//4,end+8+view['byteOffset']).reshape(241,-1)
    moved = set()
    for j,c in enumerate(anim['channels']):
        i,k = divmod(j,6)
        assert c['target']['path']=='rotation'
        idx = c['target']['node']
        if not k:
            assert idx in doc['scenes'][0]['nodes']
            angle = x = z = 0
        else:
            assert idx in node['children']
        node = doc['nodes'][idx]
        assert node['translation']==([SPAN,0,0] if k else [STARTS[i],0,-22])
        moved.update(n for n in node['children'] if 'mesh' in doc['nodes'][n])
        s = anim['samplers'][c['sampler']]
        np.testing.assert_allclose(data(s['input'])[:,0],np.linspace(0,10,241))
        q = data(s['output'])
        np.testing.assert_allclose(np.linalg.norm(q,axis=1),1,atol=1e-6)
        np.testing.assert_allclose(q,q[::-1],atol=1e-6)
        angle = angle+2*np.arctan2(q[:,1],q[:,3])
        x += SPAN*np.cos(angle)
        z -= SPAN*np.sin(angle)
        if k%2:
            np.testing.assert_allclose(z,0,atol=2e-6)
        if k==5:
            np.testing.assert_allclose(x[[0,120,240]],[16.8,8.4,16.8],atol=3e-6)
    assert len(moved)==len(list(moving())) and moved.isdisjoint(doc['scenes'][0]['nodes'])
    print(len(moved),'moving solids')
