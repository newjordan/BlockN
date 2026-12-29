import json
import struct
from itertools import product
import numpy as np
import pytest
from core.architecture import gifu_kagari as fleet
from core.architecture.timber_monuments import builder
from scripts import gifu_kagari_plates as plates


def fit(parts,p):
    for i,(_,m) in enumerate(parts):
        if i in (0,1,3,5):
            ends = {0:(-.1,.1),1:(-.26,-.1),3:(.1,.26),5:(-.38,.38)}[i]
            for x,y,z in product([-p,p],[-1-p,-1+p],ends):
                assert np.linalg.norm(m.vertices-[x,y,z],axis=1).min()<1e-8
        else:
            ends = {2:(-.26,-.1),4:(.1,.26),6:(-.27,.27),7:(-.32,-.27),8:(.27,.32)}[i]
            r = .068 if i<6 else .065 if i==6 else .11
            for x,z in product([-r,r],ends):
                assert np.linalg.norm(m.vertices-[x,0,z],axis=1).min()<1e-8


@pytest.mark.parametrize('n,d',list(product(range(9),range(3))))
def test_damage(n,d):
    parts = list(fleet.fork())
    parts[n][1].apply_translation(.02*np.eye(3)[d])
    with pytest.raises(AssertionError):
        fit(parts,.05)


@pytest.mark.parametrize('p',[.035,.05,.07])
def test_fork(p):
    parts = list(fleet.fork(p))
    fit(parts,p)
    assert all(m.is_volume for _,m in parts)
    vol = sum(parts[i][1].volume for i in (0,1,3,5))
    assert vol==pytest.approx(.32*(.52*2.12+.32*.42)+.24*(2*p)**2)
    assert .065<.068*np.cos(np.pi/48)
    spar = next(fleet.boom())[1]
    assert spar.is_volume and spar.euler_number==-2
    for x in (0,4.8):
        assert np.linalg.norm(spar.vertices-[x,.068,.08],axis=1).min()<1e-8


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
    assert len(anim['channels'])==3*len(fleet.SITES)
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
    assert moved.isdisjoint(roots) and len(moved)==60*len(fleet.SITES)
    groups = iter(tracks.values())
    for i,site in enumerate(fleet.SITES):
        boom,pan = next(groups),next(groups)
        np.testing.assert_allclose(boom['origin'],site)
        a = .12+.21*np.sin(2*np.pi*37*i/300)+2*np.arcsin(boom['rotation'][:,2])
        tip = site+4.8*np.column_stack([np.cos(a),np.sin(a),0*a])
        np.testing.assert_allclose(tip,pan['translation'],atol=5e-6)
        assert np.ptp(tip[:,1])>1.98 and min(tip[:,1])>2.07
        # GLB rotations are relative to the baked first pose.
        b = fleet.cycle()[37*i%300,1]+2*np.arcsin(pan['rotation'][:,2])
        assert np.ptp(b)>.18
        ax,ay,_ = (3600*np.diff(tip,2,axis=0)).T
        v = 30*(b[2:]-b[:-2])
        acc = 3600*np.diff(b,2)
        residual = 1.9*(acc+.85*v)+ax*np.cos(b[1:-1])+(9.81+ay)*np.sin(b[1:-1])
        assert max(abs(residual))<.01


def test_export(tmp_path):
    assert builder('gifu_kagari') is fleet.members and len(fleet.SITES)==20
    path = tmp_path/'gifu.glb'
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(plates,'members',fleet.moving)
        plates.build(path)
    check(path)
