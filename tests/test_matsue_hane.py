from collections import Counter
from itertools import product
import json
import struct
import numpy as np
import pytest
from core.architecture.matsue_hane import stock, members, moving, leaf, pivots
from core.architecture.timber_monuments import builder
from scripts import matsue_hane_plates as plates


def fit(parts,flare):
    cap,lake,bed,land = parts
    for s,key in ((1,lake),(-1,land)):
        for m,w,side in ((cap,.4,1),(bed,.4,-1),(key,.56,1),(key,.56,-1)):
            for x,t in product((-w,w),(-1,1)):
                for y,d in ((0,.09),(.29*side,.09+flare)):
                    assert np.linalg.norm(m.vertices-[x,y,.62*s+t*d],axis=1).min()<1e-8


@pytest.mark.parametrize('part',range(4))
@pytest.mark.parametrize('axis',range(3))
def test_damage(part,axis):
    parts = [m for r,m in stock()]
    fit(parts,.06)
    parts[part].apply_translation(.04*np.eye(3)[axis])
    with pytest.raises(AssertionError):
        fit(parts,.06)


@pytest.mark.parametrize('flare',[.03,.06,.1])
def test_stock(flare):
    parts = [m for r,m in stock(flare)]
    fit(parts,flare)
    assert all(m.is_volume and m.body_count==1 for m in parts)
    bore = 24*.305**2*np.sin(np.pi/24)
    assert sum(m.volume for m in parts)==pytest.approx(.8*(1.1*1.8-bore)+2*.32*.58*(.18+flare))
    assert .305*np.cos(np.pi/48)>.3


def test_citadel():
    assert builder('matsue_hane') is members
    c = Counter(r for r,m in members())
    assert c['bedbox']==c['capbox']==c['landkey']==c['lakekey']==16
    assert c['plank']==256 and c['baluster']==160 and c['shinbashira']==2

def test_motion(tmp_path,monkeypatch):
    monkeypatch.setattr(plates,'members',moving)
    path = tmp_path/'hane.glb'
    plates.build(path)
    check(path)


def check(path):
    raw = path.read_bytes()
    end = 20+struct.unpack_from('<I',raw,12)[0]
    doc = json.loads(raw[20:end])
    anim, = doc['animations']
    assert len(anim['channels'])==8
    def data(n):
        acc = doc['accessors'][n]
        view = doc['bufferViews'][acc['bufferView']]
        return np.frombuffer(raw,'<f4',view['byteLength']//4,end+8+view['byteOffset']).reshape(193,-1).astype(float)
    moved = set()
    points = np.vstack([m.vertices for _,m in leaf()])
    for i,(ch,(_,p,axis)) in enumerate(zip(anim['channels'],pivots(),strict=True)):
        node = doc['nodes'][ch['target']['node']]
        np.testing.assert_allclose(node['translation'],p)
        assert ch['target']['path']=='rotation' and len(node['children'])==83
        moved.update(node['children'])
        sampler = anim['samplers'][ch['sampler']]
        time = data(sampler['input'])[:,0]
        np.testing.assert_allclose(time,np.linspace(0,8,193))
        q = data(sampler['output'])
        theta = 2*np.arctan2(q[:,:3]@axis,q[:,3])
        assert theta.min()==pytest.approx(-1.26) and abs(theta.max())<1e-7
        assert theta.argmin()==60+24*(i//2)
        # Both leaves stay in their own half-span even as the bottom corner swings out.
        reach = np.outer(np.cos(theta),points[:,2])+np.outer(np.sin(theta),points[:,1])
        assert reach.max()<8 and reach.max(1).min()<2.8
        if i%2:
            np.testing.assert_allclose(theta,previous)
        previous = theta
    assert len(moved)==664
