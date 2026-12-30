import json
import struct
from itertools import product
import numpy as np
import pytest
from core.architecture import chichibu_taki as parade
from core.architecture.timber_monuments import builder
from scripts import chichibu_taki_plates as plates


def fit(parts,r):
    for m,x,z,hole in zip(parts,[0,parade.R,0,0,0],
                          [(.17,.33),(-.14,.33),(.17,1.27),(1.27,1.36),(-.1,.1)],
                          [r+.003,r,r,.14,.1]):
        for dx,dz in product([-hole,hole],z):
            assert np.linalg.norm(m.vertices-[x+dx,0,dz],axis=1).min()<1e-8


def stock(r):
    return [m for _,m in parade.drive(r)]+[parade.star(r+.005)]


@pytest.mark.parametrize('n,d',list(product(range(5),range(3))))
def test_damage(n,d):
    parts = stock(.065)
    parts[n].apply_translation(.02*np.eye(3)[d])
    with pytest.raises(AssertionError):
        fit(parts,.065)


@pytest.mark.parametrize('r',[.055,.06,.065])
def test_stock(r):
    parts = stock(r)
    fit(parts,r)
    m = parts[-1]
    assert m.is_volume and m.euler_number==0
    w = r+.005
    for j in range(4):
        for x,y,z in product([.38,np.sqrt(1.28-w*w)],[-w,w],[-.1,.1]):
            assert np.linalg.norm(m.vertices-[x,y,z],axis=1).min()<1e-8
        m.apply_transform(parade.turn(np.pi/2))
    assert all(m.is_volume for _,m in parade.rack())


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
    assert len(anim['channels'])==6*13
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
    assert moved.isdisjoint(roots) and len(moved)==88*13
    groups = iter(tracks.values())
    def radial(g):
        x,y,z,w = g['rotation'].T
        return np.column_stack([1-2*(y*y+z*z),2*(x*y+w*z),2*(x*z-w*y)])
    for site in parade.SITES:
        drive = next(groups)
        rotor = next(groups)
        np.testing.assert_allclose(rotor['origin'],site)
        pin = drive['origin']+parade.R*radial(drive)-site
        u,v,_ = radial(rotor).T
        angle = np.unwrap(np.arctan2(v,u))
        assert angle[-1]-angle[0]==pytest.approx(-4*np.pi)
        assert np.count_nonzero(abs(np.diff(angle))<1e-7)>=430
        # Vertex-to-pin clearance at all four reentrant slots, including
        # entry/exit where the pin centre lies beyond the pitch circle.
        x,y,_ = pin.T
        a,b = abs(x*u+y*v),abs(y*u-x*v)
        along,across = np.maximum(a,b),np.minimum(a,b)
        inside = along**2+across**2<=1.28
        assert across[inside].max()<1e-6
        assert along.min()>.38+.065
        mouth = np.sqrt(1.28-.07**2)
        assert np.hypot(np.maximum(along-mouth,0),np.maximum(.07-across,0)).min()>.065
        for j in range(4):
            train = next(groups)['translation']-site
            np.testing.assert_allclose(train,3*np.column_stack([u,v,0*u]),atol=6e-6)
            u,v = -v,u


def test_export(tmp_path,monkeypatch):
    assert builder('chichibu_taki') is parade.members
    monkeypatch.setattr(plates,'fixed',lambda: ())
    path = tmp_path/'taki.glb'
    plates.build(path)
    check(path)
