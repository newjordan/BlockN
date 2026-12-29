import json
import struct
from itertools import product
import numpy as np
import pytest
from core.architecture import kawagoe_mawari as parade
from core.architecture.timber_monuments import builder
from scripts import kawagoe_mawari_plates as plates


def fit(parts,w):
    bed,king,key,disk,track,shoe,roller = parts
    def corners(m,*axes):
        for p in product(*axes):
            assert np.linalg.norm(m.vertices-p,axis=1).min()<1e-8
    corners(bed,[-.15,.15],[-.56,-.28],[-.15,.15])
    corners(king,[-.15,.15],[.46,.59],[-w,w])
    corners(key,[-.52,.52],[.46,.59],[-w,w])
    corners(disk,[-.222,.222],[.28,.46],[0])
    for x in (1.24,1.76):
        z = x*np.tan(np.pi/32)
        for s,m in ((-1,track),(1,shoe)):
            corners(m,[x],[s*.1*x,s*.28],[-z,z])
    for x in (1.3,1.7):
        corners(roller,[x],[-.1*x,.1*x],[0])


def stack(w):
    return [m for _,m in parade.lock(w)]+[next(g)[1] for g in (parade.race(-1),parade.race(1),parade.roller())]


@pytest.mark.parametrize('i,d',list(product(range(7),range(3))))
def test_damage(i,d):
    parts = stack(.06)
    parts[i].apply_translation(.025*np.eye(3)[d])
    with pytest.raises(AssertionError):
        fit(parts,.06)


@pytest.mark.parametrize('w',[.048,.06,.072])
def test_lock(w):
    parts = stack(w)
    fit(parts,w)
    assert all(m.is_volume for m in parts)
    assert [m.euler_number for m in parts]==[0,0,2,0,2,2,2]
    assert .222*np.cos(np.pi/64)>.15*np.sqrt(2)
    for s in (-1,1):
        ring = list(parade.race(s))
        assert len(ring)==32
        for (_,a),(_,b) in zip(ring,ring[1:]+ring[:1]):
            dist = np.linalg.norm(a.vertices[:,None]-b.vertices,axis=2)
            assert (dist<1e-8).sum()==4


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
    assert len(anim['channels'])==198
    for c in anim['channels']:
        idx = c['target']['node']
        node = doc['nodes'][idx]
        assert c['target']['path']=='rotation'
        sampler = anim['samplers'][c['sampler']]
        np.testing.assert_allclose(data(sampler['input']).ravel(),np.arange(601)/60)
        q = data(sampler['output']).astype(float)
        np.testing.assert_allclose(q[[0,-1]],[node['rotation']]*2,atol=1e-6)
        axis = 0 if node['name'].startswith('spin') else 1
        assert not q[:,[1-axis,2]].any()
        np.testing.assert_allclose(np.linalg.norm(q,axis=1),1,atol=1e-7)
        tracks[idx] = 2*np.unwrap(np.arctan2(q[:,axis],q[:,3]))
    nodes = doc['nodes']
    heads = [i for i in roots if i in tracks]
    assert len(heads)==22
    for j,(stage,orbit) in enumerate(zip(heads[::2],heads[1::2])):
        assert nodes[stage]['translation']==nodes[orbit]['translation']==list(parade.SITES[j])
        a,b = tracks[stage],tracks[orbit]
        np.testing.assert_allclose(a,(-1)**j*np.pi*(1-np.cos(np.arange(601)*np.pi/300)),atol=2e-7)
        moved.update(nodes[stage]['children'])
        assert len(nodes[orbit]['children'])==16
        for k,yaw in enumerate(nodes[orbit]['children']):
            np.testing.assert_allclose(nodes[yaw]['rotation'],[0,np.sin(k*np.pi/16),0,np.cos(k*np.pi/16)],atol=1e-12)
            spin, = nodes[yaw]['children']
            moved.update(nodes[spin]['children'])
            for r in (1.3,1.7):
                np.testing.assert_allclose(r*b+.1*r*tracks[spin],0,atol=4e-7)
                np.testing.assert_allclose(r*b-.1*r*tracks[spin],r*a,atol=4e-7)
    assert moved.isdisjoint(roots)
    assert len(moved)==11*(len(list(parade.theatre('jade')))+32)
    print(len(moved),'animated members')


def test_export(tmp_path,monkeypatch):
    assert builder('kawagoe_mawari') is parade.members
    monkeypatch.setattr(plates,'fixed',lambda: ())
    path = tmp_path/'mawari.glb'
    plates.build(path)
    check(path)
