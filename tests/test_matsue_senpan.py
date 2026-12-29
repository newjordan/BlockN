import json
import struct
from itertools import product
import numpy as np
import pytest
from core.architecture.matsue_senpan import members, fleet, hub, leaf, SITES
from core.architecture.timber_monuments import builder
from scripts import matsue_senpan_plates as plates


def fit(parts,d):
    angles = np.arange(48)*np.pi/24
    radius = .12+d*(np.cos(6*angles)>.5)
    ring = np.column_stack((np.cos(angles),np.sin(angles)))*radius[:,None]
    for m,(a,b) in zip(parts,[(-.9,.9),(-.52,.52),(-.9,-.52),(.52,.9)]):
        for z in (a,b):
            expected = np.column_stack((ring,np.full(48,z)))
            delta = expected[:,None]-m.vertices
            assert np.linalg.norm(delta,axis=2).min(axis=1).max()<1e-8
    for k,m in zip(range(-6,7),parts[4:]):
        np.testing.assert_allclose(m.bounds,[[-.28,-.28,k*.08-.038],[.28,.78,k*.08+.038]])
        assert np.linalg.norm(m.vertices[:,:2],axis=1).min()==pytest.approx(.224)


def assembly(d):
    return [m for _,m in hub(d)]+[next(leaf(k))[1] for k in range(-6,7)]


@pytest.mark.parametrize('i,axis',list(product(range(17),range(3))))
def test_damage(i,axis):
    parts = assembly(.042)
    fit(parts,.042)
    parts[i].apply_translation(.02*np.eye(3)[axis])
    with pytest.raises(AssertionError):
        fit(parts,.042)


@pytest.mark.parametrize('d',[.02,.042,.06])
def test_stock(d):
    parts = assembly(d)
    fit(parts,d)
    assert all(m.is_volume and m.body_count==1 for m in parts)
    area = 24*np.sin(np.pi/24)
    assert sum(m.volume for m in parts[:4])==pytest.approx(.76*.64*2.72+1.04*area*.22**2)
    assert parts[4].volume==pytest.approx(.076*(.56*1.06-area*.224**2))
    assert .224*np.cos(np.pi/48)>.22
    for m in parts[2:4]:
        assert m.bounds[0,1]==pytest.approx(-2.4)


def test_export(tmp_path,monkeypatch):
    assert builder('matsue_senpan') is members
    monkeypatch.setattr(plates,'members',fleet)
    path = tmp_path/'fleet.glb'
    plates.build(path)
    check(path)


def check(path):
    raw = path.read_bytes()
    end = 20+struct.unpack_from('<I',raw,12)[0]
    doc = json.loads(raw[20:end])
    anim, = doc['animations']
    assert len(anim['channels'])==126
    def data(n):
        acc = doc['accessors'][n]
        view = doc['bufferViews'][acc['bufferView']]
        return np.frombuffer(raw,'<f4',view['byteLength']//4,end+8+view['byteOffset']).reshape(acc['count'],-1).astype(float)
    nodes = doc['nodes']
    roots = doc['scenes'][0]['nodes']
    moved = set()
    phase = np.linspace(0,2*np.pi,577)
    for j,p in enumerate(SITES):
        for i in range(14):
            c = anim['channels'][j*14+i]
            n = c['target']['node']
            children = nodes[n]['children']
            sampler = anim['samplers'][c['sampler']]
            values = data(sampler['output'])
            np.testing.assert_allclose(data(sampler['input'])[:,0],phase*6/np.pi,atol=1e-6)
            if i==13:
                assert n in roots and len(children)==562
                assert children[-13:]==[a['target']['node'] for a in anim['channels'][14*j:14*j+13]]
                travel = p+np.column_stack((5*np.sin(phase),.12*np.sin(3*phase+j),.4*np.sin(2*phase)))
                np.testing.assert_allclose(values,travel,atol=4e-6)
                children = children[:-13]
            else:
                assert n not in roots and len(children)==42
                np.testing.assert_allclose(np.linalg.norm(values,axis=1),1,atol=1e-7)
                assert not values[:,:2].any()
                angle = 2*np.arctan2(values[:,2],values[:,3])
                np.testing.assert_allclose(angle,.2*(i-6)*(.59+.41*np.cos(phase+.45*(j-4))),atol=1e-7)
                for idx in children:
                    node = nodes[idx]
                    acc = doc['meshes'][node['mesh']]['primitives'][0]['attributes']['POSITION']
                    x,y,z = (data(acc)+node['matrix'][12:15]).T
                    assert np.max(abs(z-.08*(i-6)))<.03801
                    assert np.hypot(x,y).max()<5.7
            assert moved.isdisjoint(children)
            moved.update(children)
    assert len(moved)==9855 and moved.isdisjoint(roots)
