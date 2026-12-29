from itertools import product
import json
import struct
import numpy as np
import pytest
from core.architecture import gion_mawashi as court
from core.architecture.timber_monuments import builder
from scripts import gion_mawashi_plates as plates


def fit(parts,d):
    for i,j in product(range(2),repeat=2):
        for k,levels in [(5*i,[.68,.84,1.16,1.42]),(5*j+2,[.84,1.16]),(5*j+3+i,[.53,1.55])]:
            for y,s,t in product(levels,[-1,1],[-1,1]):
                point = [(2*i-1)*1.16+s*(.06+d*(y-1)),y,4*j-2+t*.06]
                assert np.linalg.norm(parts[k][1].vertices-point,axis=1).min()<1e-8


@pytest.mark.parametrize('n,a',list(product([0,2,3,4,5,7,8,9],range(3))))
def test_damage(n,a):
    parts = list(court.beds())
    parts[n][1].apply_translation(np.eye(3)[a]*.03)
    with pytest.raises(AssertionError):
        fit(parts,.025)


@pytest.mark.parametrize('d',[.015,.025,.035])
def test_beds(d):
    parts = list(court.beds(d))
    fit(parts,d)
    assert all(m.is_volume for _,m in parts)
    total = sum(m.volume for r,m in parts if r in ('runner','drawkey','axle'))
    tips = .12*(.15*(.12-.79*d)+.13*(.12+.97*d))
    assert total==pytest.approx(2*.44*.74*6+2*.32**2*(4.48-.88)+4*tips)
    wheel = list(court.wheel(0,0))
    assert min(m.bounds[0,1] for _,m in wheel)==pytest.approx(0)
    area = sum(m.volume for r,m in wheel if r=='hub')/.46
    assert area==pytest.approx(8*.36**2*np.sin(np.pi/8)-.32**2)


def check(path):
    raw = path.read_bytes()
    end = 20+struct.unpack_from('<I',raw,12)[0]
    doc = json.loads(raw[20:end])
    anim, = doc['animations']
    def data(n):
        acc = doc['accessors'][n]
        view = doc['bufferViews'][acc['bufferView']]
        return np.frombuffer(raw,'<f4',view['byteLength']//4,end+8+view['byteOffset']).reshape(acc['count'],-1)
    roots = doc['scenes'][0]['nodes']
    assert len(anim['channels'])==len(court.SITES)
    moved = set()
    for i,c in enumerate(anim['channels']):
        idx = c['target']['node']
        assert idx in roots and c['target']['path']=='rotation'
        node = doc['nodes'][idx]
        assert moved.isdisjoint(node['children'])
        moved.update(node['children'])
        np.testing.assert_allclose(node['translation'],court.SITES[i])
        sampler = anim['samplers'][c['sampler']]
        np.testing.assert_allclose(data(sampler['input']).ravel(),np.arange(601)/60)
        q = data(sampler['output']).astype(float)
        np.testing.assert_allclose(np.linalg.norm(q,axis=1),1,atol=1e-7)
        assert not q[:,::2].any()
        a = 2*np.arctan2(q[:,1],q[:,3])
        np.testing.assert_allclose(a[15*(i%5)+np.arange(4)*180],np.arange(4)*np.pi/6)
        assert (np.diff(a)>=0).all()
        # Transform all ground contact vertices into the local bamboo mat.
        contacts = []
        for k in node['children']:
            child = doc['nodes'][k]
            if '.felloe.' in child['name']:
                attr = doc['meshes'][child['mesh']]['primitives'][0]['attributes']
                v = data(attr['POSITION'])+child['matrix'][12:15]
                assert min(v[:,1])>-1e-6
                contacts.extend(v[abs(v[:,1])<1e-6])
        x,y,z = np.array(contacts).T
        assert len(x)==16
        u = np.outer(np.cos(a),x)+np.outer(np.sin(a),z)
        w = np.outer(np.cos(a),z)-np.outer(np.sin(a),x)
        assert u.min()>-5.54 and u.max()<3.54 and w.min()>-6 and w.max()<3
    assert moved.isdisjoint(roots)
    return len(moved)


def test_export(tmp_path,monkeypatch):
    assert builder('gion_mawashi') is court.members and len(court.SITES)==15
    monkeypatch.setattr(court,'SITES',court.SITES[:1])
    monkeypatch.setattr(plates,'SITES',court.SITES)
    path = tmp_path/'turn.glb'
    plates.build(path)
    assert check(path)>1300
