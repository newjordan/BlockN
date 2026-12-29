from collections import Counter
from itertools import product
import json
import struct
import numpy as np
import pytest
from core.architecture.kanazawa_uchiba import stock, members, moving, hammer, pivots
from core.architecture.timber_monuments import builder
from scripts import kanazawa_uchiba_plates as plates


def fit(parts,rake):
    stile,saddle,west,east,bearing = parts
    for sign,key in ((-1,west),(1,east)):
        for m,length in ((stile,.4),(saddle,.15),(key,.64)):
            for x,z in product((.11,.29),(-length,length)):
                for h in (1.56,1.72+sign*z*rake):
                    assert np.linalg.norm(m.vertices-[sign*x,h,z],axis=1).min()<1e-8
    for x,z in product((-.4,.4),repeat=2):
        for m in (bearing,saddle):
            assert np.linalg.norm(m.vertices-[x,2,z],axis=1).min()<1e-8


@pytest.mark.parametrize('part',range(5))
@pytest.mark.parametrize('axis',range(3))
def test_damage(part,axis):
    parts = [m for r,m in stock()]
    fit(parts,.05)
    parts[part].apply_translation(.04*np.eye(3)[axis])
    with pytest.raises(AssertionError):
        fit(parts,.05)


@pytest.mark.parametrize('rake',[.02,.05,.09])
def test_stock(rake):
    parts = [m for r,m in stock(rake)]
    fit(parts,rake)
    assert all(m.is_volume and m.body_count==1 for m in parts)
    assert sum(m.volume for m in parts[:4])==pytest.approx(.8**2*2+2*.18*.16*.48)


def test_guild():
    assert builder('kanazawa_uchiba') is members
    c = Counter(r for r,m in members())
    assert c['west']==c['east']==c['saddle']==64
    assert c['anvil']==c['die']==32 and c['paper']==160
    assert c['kawara']>14000


def test_motion(tmp_path,monkeypatch):
    monkeypatch.setattr(plates,'members',moving)
    path = tmp_path/'beat.glb'
    plates.build(path)
    check(path)


def check(path):
    raw = path.read_bytes()
    end = 20+struct.unpack_from('<I',raw,12)[0]
    doc = json.loads(raw[20:end])
    anim, = doc['animations']
    assert len(anim['channels'])==32
    def data(n):
        acc = doc['accessors'][n]
        view = doc['bufferViews'][acc['bufferView']]
        return np.frombuffer(raw,'<f4',view['byteLength']//4,end+8+view['byteOffset']).reshape(193,-1).astype(float)
    moved = set()
    die = dict(hammer())['die'].vertices
    for i,(ch,(_,p,axis)) in enumerate(zip(anim['channels'],pivots(),strict=True)):
        node = doc['nodes'][ch['target']['node']]
        np.testing.assert_allclose(node['translation'],p)
        assert ch['target']['path']=='rotation' and len(node['children'])==12
        moved.update(node['children'])
        sampler = anim['samplers'][ch['sampler']]
        time = data(sampler['input'])[:,0]
        np.testing.assert_allclose(time,np.linspace(0,8,193))
        q = data(sampler['output'])
        theta = 2*np.arctan2(q[:,:3]@axis,q[:,3])
        assert theta.min()==pytest.approx(-.58) and abs(theta.max())<1e-7
        gap = p[1]+np.outer(np.cos(theta),die[:,1])-np.outer(np.sin(theta),die[:,2])-1.4
        assert gap.min()>-1e-7 and gap.min(1).max()>1.6
        np.testing.assert_array_equal(np.where(gap.min(1)<1e-7)[0],np.arange(3*(i%16),193,48))
    assert len(moved)==384
