import json
import struct
from itertools import product
import numpy as np
import pytest
from core.architecture import takayama_azusa as dolls
from core.architecture.timber_monuments import builder
from scripts import takayama_azusa_plates as plates


def joint(r):
    return list(dolls.stock(0,r))[:5]+list(dolls.stock(1,r))[:1]


def fit(parts,r):
    for (role,m),(z,h) in zip(parts,[(-.215,.085),(.215,.085),(0,.34),(-.38,.04),(.38,.04),(0,.12)],strict=True):
        radius = {'capnut':.16,'wrist':r+.004}.get(role,r)
        for s in (-1,1):
            for y in (-radius,radius):
                assert np.linalg.norm(m.vertices-[0,y,z+s*h],axis=1).min()<1e-8


@pytest.mark.parametrize('n,d',list(product(range(6),range(3))))
def test_damage(n,d):
    parts = joint(.095)
    parts[n][1].apply_translation(.02*np.eye(3)[d])
    with pytest.raises(AssertionError):
        fit(parts,.095)


@pytest.mark.parametrize('r',[.08,.095,.11])
def test_bores(r):
    parts = joint(r)
    fit(parts,r)
    assert r<(r+.004)*np.cos(np.pi/48)
    for role,m in parts:
        assert m.is_volume
        if role in ('fork','wrist'):
            hole = 24*(r+.004*(role=='wrist'))**2*np.sin(np.pi/24)
            assert m.euler_number==0
            assert m.volume==pytest.approx(m.extents[2]*(.42*1.76-hole))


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
    assert len(anim['channels'])==11*len(dolls.SITES)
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
    assert moved.isdisjoint(roots) and len(moved)==176*len(dolls.SITES)
    groups = iter(tracks.values())
    for site in dolls.SITES:
        fork,wrist,arrow,upper,lower,top,bottom = [next(groups) for _ in range(7)]
        nock = arrow['translation']
        np.testing.assert_allclose(np.ptp(nock[:,0]),1.65,atol=7e-6)
        np.testing.assert_allclose(fork['translation'],wrist['translation'])
        def endpoint(track,rest):
            q = track['rotation']
            angle = 2*np.arctan2(q[:,2],q[:,3])
            return (track.get('translation',track['origin']) + rest*np.cos(angle[:,None])
                    + np.cross([0,0,1],rest)*np.sin(angle[:,None]))
        shoulder = np.add(site,[-1.6,0,0])
        np.testing.assert_allclose(endpoint(fork,shoulder-fork['origin'])-shoulder,0,atol=9e-6)
        np.testing.assert_allclose(endpoint(wrist,arrow['origin']-wrist['origin']),nock,atol=9e-6)
        for sign,limb,string in [(1,upper,top),(-1,lower,bottom)]:
            np.testing.assert_allclose(string['translation'],nock)
            grip = limb['origin']
            d = grip[0]-arrow['origin'][0]
            u = (d*d-1.4)/(2*d)
            v = np.array([u,sign*np.sqrt(3.4**2-u*u),0])
            tip = endpoint(string,v)
            np.testing.assert_allclose(tip,endpoint(limb,arrow['origin']+v-grip),atol=9e-6)


def test_export(tmp_path):
    assert builder('takayama_azusa') is dolls.members and len(dolls.SITES)==11
    path = tmp_path/'dolls.glb'
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(plates,'members',dolls.moving)
        plates.build(path)
    check(path)
