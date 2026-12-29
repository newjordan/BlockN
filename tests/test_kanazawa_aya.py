import json
import struct
from itertools import product
import numpy as np
import pytest
from core.architecture import kanazawa_aya as fleet
from core.architecture.timber_monuments import builder
from scripts import kanazawa_aya_plates as plates


def fit(parts,w):
    for i,bounds in [(0,(-.14,.14,-3.3,3.3)),(1,(-.36,-.14,-2.84,-2.36)),
                     (2,(-.36,-.23,-2.74,-2.46)),(8,(.14,.36,-2.84,-2.36)),(9,(.23,.36,-2.74,-2.46))]:
        for p in product([-w,w],bounds[:2],bounds[2:]):
            assert np.linalg.norm(parts[i].vertices-p,axis=1).min()<1e-8


@pytest.mark.parametrize('n,d',list(product([0,1,2,8,9],range(3))))
def test_damage(n,d):
    parts = [m for _,m in fleet.rocker()]
    parts[n].apply_translation(.02*np.eye(3)[d])
    with pytest.raises(AssertionError):
        fit(parts,.07)


@pytest.mark.parametrize('w',[.05,.07,.09])
def test_stock(w):
    parts = [m for _,m in fleet.rocker(w)]
    fit(parts,w)
    assert all(m.is_volume for m in parts)
    assert parts[0].volume==pytest.approx((.46**2-4*w*.09)*6.6)
    for i in (2,5,9,12):
        assert parts[i].volume==pytest.approx((4.64*.42-.46*.23-2*w*.13)*.28)
    assert all(m.euler_number==0 for r,m in fleet.harness(1) if r in ('slot','eye'))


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
    assert len(anim['channels'])==12*len(fleet.SITES)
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
    assert moved.isdisjoint(roots) and len(moved)==137*len(fleet.SITES)
    groups = iter(tracks.values())
    def theta(track):
        q = track['rotation']
        return 2*np.arctan2(q[:,2],q[:,3])
    for site in fleet.SITES:
        angle = theta(next(groups))
        for s in (-1,1):
            h = next(groups)['translation']-site
            np.testing.assert_allclose(h[:,1],2*s*np.sin(angle),atol=2e-6)
            assert (2-2*np.cos(angle)+.085).max()<.34
            for d in (-1,1):
                warp = next(groups)
                a = theta(warp)
                length = (2*s-5*d)*warp['scale'][:,0]
                np.testing.assert_allclose(5*d+length*np.cos(a),2*s,atol=1e-6)
                np.testing.assert_allclose(length*np.sin(a),h[:,1],atol=2e-6)
        z = next(groups)['translation'][:,2]-site[2]
        assert np.ptp(z)==6 and np.count_nonzero(np.diff(z>=0)) in (7,8,9)
        assert abs(h[abs(z)<2.72,1]).min()>.89


def test_export(tmp_path,monkeypatch):
    assert builder('kanazawa_aya') is fleet.members and len(fleet.SITES)==14
    monkeypatch.setattr(fleet,'SITES',fleet.SITES[:1])
    monkeypatch.setattr(plates,'members',fleet.moving)
    path = tmp_path/'aya.glb'
    plates.build(path)
    check(path)
