import json
import struct
from itertools import product
import numpy as np
import pytest
from core.architecture import aomori_ho as parade
from core.architecture.timber_monuments import builder
from scripts import aomori_ho_plates as plates


def stack(r):
    return [parade.slot(r),*(m.apply_translation([0,2.675,0]) for _,m in parade.comb(r))]


def fit(parts,r):
    slot,comb,*teeth = parts
    def at(m,x,y,z):
        assert np.linalg.norm(m.vertices-[x,y,z],axis=1).min()<1e-8
    for s in (-1,1):
        at(slot,s*(r+.003),2.675,s*.08)
        at(slot,0,2.675+s*1.575,s*.08)
        for i in parade.TEETH:
            x = 1.2*i
            at(comb,x+s*(r+.003),2.675,.23+s*.08)
            at(teeth[8+2*i],x+s*r,2.675,.1+s*.21)
            at(teeth[9+2*i],x+s*.121,2.675,-.135+s*.025)
        j = 18 if s<0 else 20
        at(teeth[j],s*4.96,2.515,.15)
        at(teeth[j+1],s*5.2+.091,2.755,.55)


@pytest.mark.parametrize('n,d',list(product(range(24),range(3))))
def test_damage(n,d):
    parts = stack(.065)
    parts[n].apply_translation(.02*np.eye(3)[d])
    with pytest.raises(AssertionError):
        fit(parts,.065)


@pytest.mark.parametrize('r',[.055,.065,.075])
def test_joint(r):
    parts = stack(r)
    fit(parts,r)
    assert all(m.is_volume and m.body_count==1 for m in parts)
    assert [m.euler_number for m in parts[:2]]==[0,-16]
    assert parts[0].volume==pytest.approx((.32*3.47-2*(r+.003)*3.15)*.16)
    assert r<(r+.003)*np.cos(np.pi/48)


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
    assert len(anim['channels'])==150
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
    assert moved.isdisjoint(roots) and len(moved)==15*(23+9*21)
    groups = iter(tracks.values())
    for site in parade.SITES:
        comb = next(groups)['translation']-site
        assert abs(comb[:,[0,2]]).max()<1e-6
        assert np.ptp(comb[:,1])>1.899
        for i in parade.TEETH:
            feather = next(groups)
            np.testing.assert_allclose(feather['origin'],np.array(site)+[.7*i,0,0])
            x,y,z,w = feather['rotation'].T
            assert not x.any() and not y.any()
            u,v = 1-2*z*z,2*z*w
            dx,dy = .5*i,comb[:,1]
            assert abs(dx*u+dy*v).max()<1e-6
            along = dy*u-dx*v
            assert along.min()>1.165 and along.max()<4.185
            if abs(i)==4:
                assert np.ptp(7*v)>2.05
    assert next(groups,None) is None


def test_export(tmp_path,monkeypatch):
    assert builder('aomori_ho') is parade.members
    monkeypatch.setattr(plates,'fixed',lambda: ())
    path = tmp_path/'ho.glb'
    plates.build(path)
    check(path)
