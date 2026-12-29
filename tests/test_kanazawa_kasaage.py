import json
import struct
from itertools import product
import numpy as np
import pytest
from core.architecture import kanazawa_kasaage as garden
from core.architecture.timber_monuments import builder
from scripts import kanazawa_kasaage_plates as plates


def fit(parts,w):
    for m in parts:
        for x,b in [(.76,w),(1.05,.09)]:
            for y,z in product([-.27,.27],[-b,b]):
                assert np.linalg.norm(m.vertices-[x,y,z],axis=1).min()<1e-8


@pytest.mark.parametrize('i,d',list(product(range(2),range(3))))
def test_damage(i,d):
    parts = [m for _,m in garden.sector()]
    parts[i].apply_translation(.02*np.eye(3)[d])
    with pytest.raises(AssertionError):
        fit(parts,.145)


@pytest.mark.parametrize('w',[.11,.145,.18])
def test_dovetail(w):
    parts = [m for _,m in garden.sector(w)]
    fit(parts,w)
    assert all(m.is_volume for m in parts)
    assert sum(m.volume for m in parts)==pytest.approx(.54*((1.05**2-.48**2)*np.tan(np.pi/12)+.3*.18))
    assert parts[1].volume==pytest.approx(.54*(.29*(w+.09)+.3*.18))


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
    assert len(anim['channels'])==49*len(garden.SITES)
    for c in anim['channels']:
        idx = c['target']['node']
        assert idx in roots
        node = doc['nodes'][idx]
        moved.update(node['children'])
        sampler = anim['samplers'][c['sampler']]
        np.testing.assert_allclose(data(sampler['input']).ravel(),np.arange(601)/60)
        key = c['target']['path']
        a = data(sampler['output'])
        np.testing.assert_allclose(a[[0,-1]],[node[key]]*2,atol=2e-6)
        tracks.setdefault(idx,dict(origin=np.array(node['translation'])))[key] = a
    assert moved.isdisjoint(roots) and len(moved)==420*len(garden.SITES)
    groups = iter(tracks.values())
    for p in garden.SITES:
        runner = next(groups)['translation']
        assert np.ptp(runner[:,1])>2
        for angle in garden.RAYS:
            d = np.array([np.cos(angle),0,-np.sin(angle)])
            axis = np.cross(d,[0,1,0])
            spar,strut,drop = next(groups),next(groups),next(groups)['translation']
            np.testing.assert_allclose(spar['origin'],p+1.28*d)
            np.testing.assert_allclose(strut['translation'],runner+1.28*d,atol=7e-6)
            def end_of(track,rest):
                q = track['rotation']
                np.testing.assert_allclose(np.linalg.norm(q,axis=1),1)
                a = 2*np.arctan2(q[:,:3]@axis,q[:,3])
                return (track.get('translation',track['origin'])+np.cos(a[:,None])*rest+
                        np.sin(a[:,None])*np.cross(axis,rest))
            arm = drop[0]-spar['origin']
            brace = spar['origin']+arm/2-strut['origin']
            np.testing.assert_allclose([np.linalg.norm(arm),np.linalg.norm(brace)],[7,4],atol=6e-6)
            np.testing.assert_allclose(end_of(spar,arm),drop,atol=1e-5)
            np.testing.assert_allclose(end_of(strut,brace),(drop+spar['origin'])/2,atol=1e-5)


def test_export(tmp_path,monkeypatch):
    assert builder('kanazawa_kasaage') is garden.members
    assert len(garden.SITES)==14
    monkeypatch.setattr(garden,'SITES',garden.SITES[:1])
    monkeypatch.setattr(plates,'members',garden.moving)
    path = tmp_path/'garden.glb'
    plates.build(path)
    check(path)
