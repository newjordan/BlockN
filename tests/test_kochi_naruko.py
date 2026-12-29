import json
import struct
from itertools import product
import numpy as np
import pytest
from core.architecture.kochi_naruko import fork, tongue, groups, moving, members
from core.architecture.timber_monuments import builder
from scripts import kochi_naruko_plates as plates


def assembly(r):
    parts = [m for _,m in fork(r)]
    for k in range(3):
        eye = next(tongue(1,k,r))[1]
        parts.append(eye.apply_translation([(k-1)*1.6,0,0]))
    return parts


def fit(parts,r):
    np.testing.assert_allclose(parts[0].bounds,[[-2.81,-.28,-.28],[2.85,.28,.28]])
    for m,x,w,bore in zip(parts[1:],[2.685,-2.4,-.8,.8,2.4,-1.6,0,1.6],
                          [.105]+[.18]*4+[.6]*3,[r]*5+[r+.008]*3):
        np.testing.assert_allclose(m.bounds[:,0],[x-w,x+w])
        radii = np.linalg.norm(m.vertices[:,1:],axis=1)
        np.testing.assert_allclose(np.sort(radii)[:96],bore)


@pytest.mark.parametrize('i,axis',list(product(range(9),range(3))))
def test_damage(i,axis):
    parts = assembly(.15)
    fit(parts,.15)
    parts[i].apply_translation(np.eye(3)[axis]*.02)
    with pytest.raises(AssertionError):
        fit(parts,.15)


@pytest.mark.parametrize('r',[.12,.15,.18])
def test_stock(r):
    parts = assembly(r)
    fit(parts,r)
    assert all(m.is_volume and m.body_count==1 for m in parts)
    area = 24*np.sin(np.pi/24)
    assert parts[0].volume==pytest.approx(area*(.23*.28**2+5.43*r*r))
    assert parts[1].volume==pytest.approx(area*.21*(.27**2-r*r))
    assert parts[2].volume==pytest.approx(.36*(.72**2-area*r*r))
    # Even between frames the flat-soled eye fits inside the paddle setback.
    assert np.linalg.norm(parts[6].vertices[:,1:],axis=1).max()<.36


def test_strikes(tmp_path,monkeypatch):
    assert builder('kochi_naruko') is members
    monkeypatch.setattr(plates,'members',moving)
    path = tmp_path/'trial.glb'
    plates.build(path)
    check(path)


def check(path):
    raw = path.read_bytes()
    end = 20+struct.unpack_from('<I',raw,12)[0]
    doc = json.loads(raw[20:end])
    anim, = doc['animations']
    assert len(anim['channels'])==78
    def data(n):
        acc = doc['accessors'][n]
        view = doc['bufferViews'][acc['bufferView']]
        return np.frombuffer(raw,'<f4',view['byteLength']//4,end+8+view['byteOffset']).reshape(acc['count'],-1).astype(float)
    nodes = doc['nodes']
    roots = doc['scenes'][0]['nodes']
    moved = set()
    hits = 0
    for n,(j,s,k,p) in enumerate(groups()):
        c = anim['channels'][n]
        idx = c['target']['node']
        assert idx in roots
        np.testing.assert_allclose(nodes[idx]['translation'],p)
        children = nodes[idx]['children']
        assert len(children)==20 and 'hammer' in nodes[children[6]]['name']
        moved.update(children)
        sampler = anim['samplers'][c['sampler']]
        np.testing.assert_allclose(data(sampler['input']).ravel(),np.arange(481)/60)
        q = data(sampler['output'])
        assert q.shape==(481,4) and not q[:,1:3].any()
        np.testing.assert_allclose(np.linalg.norm(q,axis=1),1,atol=1e-7)
        a = -s*2*np.arctan2(q[:,0],q[:,3])
        assert a.min()>=0 and a.max()==pytest.approx(.94)
        # Closest hammer corner to board; zero gap is an actual strike.
        gap = .36+6*np.sin(a)-.36*np.cos(a)
        actual = np.flatnonzero(gap<1e-6).tolist()
        assert actual==anim['extras']['impactFramesByChannel'][n]
        assert actual==list(range((5*j+3*k+8*(s>0))%30,481,30))
        hits += sum(frame<480 for frame in actual)
    assert hits==1248 and len(moved)==1560 and moved.isdisjoint(roots)
