import json
import struct
from itertools import product
import numpy as np
import pytest
from core.architecture import koromo_yumi as parade
from core.architecture.timber_monuments import builder
from scripts import koromo_yumi_plates as plates


def stack(r):
    upper,left,right,peg,*_ = parade.elbow(r)
    return [upper[1],left[1],right[1],peg[1],*(m for role,m in parade.sleeve(r) if role=='bracer')]


def fit(parts,r):
    for i,(m,z,w) in enumerate(zip(parts,[0,-.105,.105,0,-.21,.21],[.08,.02,.02,.31,.08,.08])):
        bore = r if i==3 else r+.003
        for dx,h in product([-bore,bore],[z-w,z+w]):
            x = dx+(parade.ARM if i<4 else 0)
            assert np.linalg.norm(m.vertices-[x,0,h],axis=1).min()<1e-8


@pytest.mark.parametrize('n,d',list(product(range(6),range(3))))
def test_damage(n,d):
    parts = stack(.065)
    parts[n].apply_translation(.02*np.eye(3)[d])
    with pytest.raises(AssertionError):
        fit(parts,.065)


@pytest.mark.parametrize('r',[.055,.065,.075])
def test_fork(r):
    fit(stack(r),r)
    assert r<(r+.003)*np.cos(np.pi/48)
    for length in (.52,parade.ARM,parade.LIMB):
        m = parade.rail(length,.21,r)
        assert m.is_volume and m.euler_number==-2
        assert np.linalg.norm(m.vertices[:,:2]-[length,0],axis=1).min()==pytest.approx(r+.003)
    assert all(m.is_volume for _,m in parade.elbow(r))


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
    assert len(anim['channels'])==10*13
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
    assert moved.isdisjoint(roots) and len(moved)==46*13
    groups = iter(tracks.values())
    def radial(g):
        x,y,z,w = g['rotation'].T
        return np.column_stack([1-2*(y*y+z*z),2*(x*y+w*z),2*(x*z-w*y)])
    for site in parade.SITES:
        upper,lower,hand = [next(groups) for _ in range(3)]
        elbow = site+parade.ARM*radial(upper)
        np.testing.assert_allclose(elbow,lower['translation'],atol=5e-6,rtol=0)
        nock = hand['translation']
        np.testing.assert_allclose(elbow+parade.ARM*radial(lower),nock,atol=5e-6,rtol=0)
        assert np.ptp(nock[:,0])==pytest.approx(2.06,abs=.0001)
        for sign in (-1,1):
            limb,cord = next(groups),next(groups)
            np.testing.assert_allclose(limb['origin'],np.array(site)+[3.7,sign*.26,0])
            np.testing.assert_array_equal(cord['translation'],nock)
            tip = limb['origin']+parade.LIMB*radial(limb)
            np.testing.assert_allclose(tip,nock+parade.CORD*radial(cord),atol=9e-6,rtol=0)
            assert np.all(sign*(tip[:,1]-site[1])>2.8)


def test_export(tmp_path,monkeypatch):
    assert builder('koromo_yumi') is parade.members
    monkeypatch.setattr(plates,'fixed',lambda: ())
    path = tmp_path/'koromo.glb'
    plates.build(path)
    check(path)
