import json
import struct
from itertools import product
import numpy as np
import pytest
from core.architecture import matsumoto_mai as fleet
from core.architecture.timber_monuments import builder
from scripts import matsumoto_mai_plates as plates


def fit(parts,r):
    for i,(_,m) in enumerate(parts):
        if i==0:
            radius,ends = r,[-.81,.81]
        elif i==1:
            radius,ends = r+.003,[-.8,-.64]
        elif i==2:
            radius,ends = r+.003,[-.118,-.032]
        else:
            radius,ends = r+.003,[-.03,.03]
        for x,z in product([-radius,radius],ends):
            assert np.linalg.norm(m.vertices-[x,0,z],axis=1).min()<1e-8


def stack(r):
    fixed = list(fleet.pivot(r))
    return [fixed[0],fixed[2],fixed[11],next(fleet.leaf(0,r))]


@pytest.mark.parametrize('n,d',list(product(range(4),range(3))))
def test_damage(n,d):
    parts = stack(.065)
    parts[n][1].apply_translation(.02*np.eye(3)[d])
    with pytest.raises(AssertionError):
        fit(parts,.065)


@pytest.mark.parametrize('r',[.055,.065,.075])
def test_stack(r):
    fit(stack(r),r)
    assert all(m.is_volume for _,m in fleet.pivot(r))
    assert r<(r+.003)*np.cos(np.pi/48)
    for i in range(-4,5):
        rib,bush,pin,*tiles = [m for _,m in fleet.leaf(i,r)]
        assert rib.euler_number==-2 and rib.is_volume
        assert len(tiles)==48 and all(m.is_volume for m in tiles)
        assert (r+.002)<(r+.003)*np.cos(np.pi/48)
        for m,radius in [(rib,r+.003),(bush,.041),(pin,.039)]:
            radii = np.linalg.norm(m.vertices[:,:2]-[0,4],axis=1)
            assert (radii.max() if m is pin else radii.min())==pytest.approx(radius)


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
    assert len(anim['channels'])==41*len(fleet.SITES)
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
    assert moved.isdisjoint(roots) and len(moved)==483*len(fleet.SITES)
    groups = iter(tracks.values())
    for j,site in enumerate(fleet.SITES):
        phase = np.pi*np.arange(601)/300+j*.91
        gap = .18+.1*np.cos(phase)
        tips,knees = [],[]
        def delta(g):
            q = g['rotation']
            return 2*np.arctan2(q[:,2],q[:,3])
        for i in range(-4,5):
            rib = next(groups)
            np.testing.assert_allclose(rib['origin'],site)
            a = delta(rib)+.26*np.sin(phase[0])+i*gap[0]
            np.testing.assert_allclose(a,.26*np.sin(phase)+i*gap,atol=2e-7)
            tips.append(site+4*np.column_stack([-np.sin(a),np.cos(a),0*a]))
            if i<4:
                knees.append([next(groups),next(groups)])
        for i,pair in enumerate(knees):
            p,q = tips[i:i+2]
            outside = (p+q)/2-site
            h = np.sqrt(.72**2-np.sum((p-q)**2,axis=1)/4)
            knee = site+outside*(1+h/np.linalg.norm(outside,axis=1))[:,None]
            for g,tip in zip(pair,[p,q]):
                np.testing.assert_allclose(g['translation'],tip,atol=5e-6,rtol=0)
                v = knee[0]-tip[0]
                u = delta(g)+np.arctan2(v[1],v[0])
                end = g['translation']+.72*np.column_stack([np.cos(u),np.sin(u),0*u])
                np.testing.assert_allclose(end,knee,atol=6e-6,rtol=0)
        assert np.ptp(np.linalg.norm(tips[0]-tips[-1],axis=1))>4.6


def test_export(tmp_path):
    assert builder('matsumoto_mai') is fleet.members and len(fleet.SITES)==17
    path = tmp_path/'gifu.glb'
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(plates,'members',fleet.moving)
        plates.build(path)
    check(path)
