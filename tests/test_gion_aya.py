import json
import struct
from itertools import product
import numpy as np
import pytest
from core.architecture import gion_aya as parade
from core.architecture.timber_monuments import builder
from scripts import gion_aya_plates as plates


def fit(parts,w):
    for m,y in zip(parts[:2],[-1.9,1.9]):
        for x,dx,dy,z in product([-2.5,2.5],[-w-.006,w+.006],[-.12,.12],[-w-.006,w+.006]):
            assert np.linalg.norm(m.vertices-[x+dx,y+dy,z],axis=1).min()<1e-8
    for i,m in enumerate(parts[2:]):
        for dx,y,z in product([-.038,.038],[-.07,.07],[-.036,.036]):
            assert np.linalg.norm(m.vertices-[.4*i-1.7+dx,y,z],axis=1).min()<1e-8


@pytest.mark.parametrize('n,d',list(product(range(12),range(3))))
def test_damage(n,d):
    parts = [m for _,m in parade.frame(1)]
    parts[n].apply_translation(.025*np.eye(3)[d])
    with pytest.raises(AssertionError):
        fit(parts,.11)


@pytest.mark.parametrize('w',[.09,.11,.13])
def test_stock(w):
    parts = [m for _,m in parade.frame(1,w)]
    fit(parts,w)
    assert all(m.is_volume and m.body_count==1 for m in parts)
    assert [m.euler_number for m in parts]==[-2]*2+[0]*10
    assert parts[0].volume==pytest.approx(.24*(5.7*.38-8*(w+.006)**2))


def check(path):
    raw = path.read_bytes()
    end = 20+struct.unpack_from('<I',raw,12)[0]
    doc = json.loads(raw[20:end])
    anim, = doc['animations']
    def data(n):
        acc = doc['accessors'][n]
        view = doc['bufferViews'][acc['bufferView']]
        return np.frombuffer(raw,'<f4',view['byteLength']//4,end+8+view['byteOffset']).reshape(acc['count'],-1)
    tracks = {}
    moved = set()
    roots = doc['scenes'][0]['nodes']
    assert len(anim['channels'])==187
    for c in anim['channels']:
        idx = c['target']['node']
        assert idx in roots
        node = doc['nodes'][idx]
        moved.update(node['children'])
        sampler = anim['samplers'][c['sampler']]
        np.testing.assert_allclose(data(sampler['input']).ravel(),np.arange(601)/60)
        key = c['target']['path']
        a = data(sampler['output']).astype(float)
        np.testing.assert_allclose(a[[0,-1]],[node[key]]*2,atol=2e-6)
        tracks.setdefault(idx,dict(origin=np.array(node['translation'])))[key] = a
    assert moved.isdisjoint(roots) and len(moved)==69*17
    groups = iter(tracks.values())
    for site in parade.SITES:
        boat = next(groups)['translation']-site
        assert np.ptp(boat[:,0])==pytest.approx(6.84,abs=1e-5)
        for s in (-1,1):
            eye = next(groups)['translation']-site
            if s<0:
                first = eye
            else:
                np.testing.assert_allclose(first,-eye,atol=2e-6)
            for d in (-1,1):
                g = next(groups)
                x,y,z,w = g['rotation'].T
                axis = np.column_stack([1-2*(y*y+z*z),2*(x*y+w*z),2*(x*z-w*y)])
                end = g['origin']-site+axis*g['scale'][:,0,None]
                np.testing.assert_allclose(end,eye,atol=2e-6)
                if d<0:
                    # Nearest edge of the boat to the front fell, during crossing.
                    crossing = abs(boat[:,0])<2.52
                    assert crossing.any()
                    assert (abs(end[crossing,1])*1.06/(2.2+s*.3)>.092+.025).all()


def test_export(tmp_path,monkeypatch):
    assert builder('gion_aya') is parade.members
    monkeypatch.setattr(plates,'fixed',lambda: ())
    path = tmp_path/'aya.glb'
    plates.build(path)
    check(path)
