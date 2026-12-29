import json
import struct
from itertools import product
import numpy as np
import pytest
from core.architecture import aomori_raijin as dolls
from core.architecture.timber_monuments import builder
from scripts import aomori_raijin_plates as plates


def fit(parts,w):
    arbor = parts[0][1]
    for s,(cam,pin,cap) in zip((-1,1),(parts[1:4],parts[4:])):
        for x,y in product((-w,w),repeat=2):
            for m,ends in [(arbor,[2*s]),(cam[1],[1.3*s-.21,1.3*s+.21])]:
                for z in ends:
                    assert np.linalg.norm(m.vertices-[x,y,z],axis=1).min()<1e-8
        for (_,m),z,h,r in [(pin,2.36,.36,.145),(cap,2.8,.08,.25)]:
            for d in (-1,1):
                assert np.linalg.norm(m.vertices-[r,0,s*z+d*h],axis=1).min()<1e-8


@pytest.mark.parametrize('n,d',list(product(range(7),range(3))))
def test_damage(n,d):
    parts = list(dolls.drive())
    parts[n][1].apply_translation(.02*np.eye(3)[d])
    with pytest.raises(AssertionError):
        fit(parts,.18)


@pytest.mark.parametrize('w',[.16,.18,.21])
def test_square(w):
    parts = list(dolls.drive(w))
    fit(parts,w)
    for role,m in parts:
        assert m.is_volume
        if role=='eccentric':
            assert m.euler_number==0
            assert m.volume==pytest.approx(.42*(64*np.sin(np.pi/64)-4*w*w))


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
    assert len(anim['channels'])==2*len(dolls.SITES)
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
    assert moved.isdisjoint(roots) and len(moved)==1680*len(dolls.SITES)
    groups = iter(tracks.values())
    for site in dolls.SITES:
        drive,rocker = next(groups),next(groups)
        np.testing.assert_allclose(rocker['origin'],site)
        np.testing.assert_allclose(drive['origin']-site,[2.4,-1.36,0])
        def angle(track):
            q = track['rotation']
            return 2*np.arctan2(q[:,2],q[:,3])
        a = angle(drive)
        b = angle(rocker)
        assert np.ptp(b)>.43
        assert np.unwrap(a)[-1]==pytest.approx(4*np.pi)
        # Transform actual rest-pose rim vertices into the moving shoe frame.
        nodes = doc['nodes']
        def points(track,role):
            idx = next(k for k,v in tracks.items() if v is track)
            for child in nodes[idx]['children']:
                node = nodes[child]
                if node['name'].split('.')[1]==role:
                    mesh = doc['meshes'][node['mesh']]
                    yield data(mesh['primitives'][0]['attributes']['POSITION'])+node['matrix'][12:15]
        shoes = list(points(rocker,'shoe'))
        assert len(shoes)==2
        for cam,shoe in zip(points(drive,'eccentric'),shoes,strict=True):
            assert abs(cam[:,2].mean()-shoe[:,2].mean())<1e-5
            x,y = cam[:,:2].T
            # Recover the long axis from the exported shoe outline.
            from scipy.spatial import ConvexHull
            xy = shoe[:,:2]
            hull = xy[ConvexHull(xy).vertices]
            edges = hull-np.roll(hull,1,axis=0)
            edge = edges[np.linalg.norm(edges,axis=1).argmax()]
            initial = np.arctan(edge[1]/edge[0])
            tilt = b+initial
            height = (np.sin(a-tilt)[:,None]*x+np.cos(a-tilt)[:,None]*y).max(1)
            gap = 2.4*np.sin(tilt)+1.36*np.cos(tilt)-.36-height
            assert gap.min()>-2e-6 and gap.max()<.000304


def test_export(tmp_path):
    assert builder('aomori_raijin') is dolls.members and len(dolls.SITES)==9
    path = tmp_path/'dolls.glb'
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(plates,'members',dolls.moving)
        plates.build(path)
    check(path)
