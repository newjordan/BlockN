from collections import Counter
import json
import struct
import numpy as np
import pytest
from core.architecture.awa_chochin import stock, members, moving, pivots, cage
from core.architecture.timber_monuments import builder
from scripts import awa_chochin_plates as plates


def fit(parts,w):
    collar,post,low,high = parts
    for axis,y,peg in ((0,.22,low),(2,.58,high)):
        for m,d in ((peg,1),(collar,.84),(collar,.24),(post,.24)):
            for x in (-d,d):
                for h in (y-w,y+w):
                    for z in (-w,w):
                        p = [x,h,z] if axis==0 else [z,h,x]
                        assert np.linalg.norm(m.vertices-p,axis=1).min()<1e-8


@pytest.mark.parametrize('part',range(4))
@pytest.mark.parametrize('axis',range(3))
def test_damage(part,axis):
    parts = [m for r,m in stock()]
    fit(parts,.06)
    parts[part].apply_translation(.04*np.eye(3)[axis])
    with pytest.raises(AssertionError):
        fit(parts,.06)


@pytest.mark.parametrize('w',[.04,.06,.08])
def test_stock(w):
    parts = [m for r,m in stock(w)]
    fit(parts,w)
    assert all(m.is_volume and m.body_count==1 for m in parts)
    assert sum(m.volume for m in parts)==pytest.approx(1.68**2*.8+.48**2*5.7+2*.32*(2*w)**2)


def test_beacons():
    assert builder('awa_chochin') is members
    c = Counter(r for r,m in members())
    assert c['collar']==c['shoe']==c['high']==c['low']==9
    assert c['paper']+c['indigo']+c['poppy']==8640
    assert c['rib']==171 and c['spire']==3


def test_running_fit():
    shoe,lid,*rest = [m for r,m in cage()]
    for ring in (shoe,lid):
        assert np.linalg.norm(ring.vertices[:,::2],axis=1).min()*np.cos(np.pi/48)>.39
    assert shoe.bounds[0,1]==pytest.approx(dict(stock())['collar'].bounds[1,1])
    radius = max(np.linalg.norm(m.vertices[:,::2],axis=1).max() for m in rest)
    assert radius==pytest.approx(2.5+1.08+.036+.039)
    assert radius<4.96  # inner rail face


def test_motion(tmp_path,monkeypatch):
    monkeypatch.setattr(plates,'members',moving)
    path = tmp_path/'light.glb'
    plates.build(path)
    check(path)


def check(path):
    raw = path.read_bytes()
    end = 20+struct.unpack_from('<I',raw,12)[0]
    doc = json.loads(raw[20:end])
    anim, = doc['animations']
    assert len(anim['channels'])==9
    def data(n):
        acc = doc['accessors'][n]
        view = doc['bufferViews'][acc['bufferView']]
        return np.frombuffer(raw,'<f4',view['byteLength']//4,end+8+view['byteOffset']).reshape(193,-1).astype(float)
    moved = set()
    for i,(ch,(_,p,axis)) in enumerate(zip(anim['channels'],pivots(),strict=True)):
        node = doc['nodes'][ch['target']['node']]
        np.testing.assert_allclose(node['translation'],p)
        assert ch['target']['path']=='rotation' and len(node['children'])==993
        moved.update(node['children'])
        sampler = anim['samplers'][ch['sampler']]
        time = data(sampler['input'])[:,0]
        np.testing.assert_allclose(time,np.linspace(0,8,193))
        q = data(sampler['output'])
        np.testing.assert_allclose(np.linalg.norm(q,axis=1),1,atol=1e-7)
        theta = 2*np.unwrap(np.arctan2(q[:,1],q[:,3]))
        assert np.all(np.diff(theta)*axis[1]>0)
        assert abs(theta[-1]-theta[0])==pytest.approx(2*(1+i%2)*np.pi)
    assert len(moved)==8937
