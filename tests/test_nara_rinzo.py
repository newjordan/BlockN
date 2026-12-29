import json
import struct
from itertools import product
import numpy as np
import pytest
from core.architecture import nara_rinzo as nara
from core.architecture.timber_monuments import builder
from scripts import nara_rinzo_plates as plates


def fit(parts,r):
    shoe,liner,journal,axle = parts
    for m,a,b,h in [(shoe,1.6,0,1),(liner,.91,.27,1.06),(journal,.83,.31,1.36),
                    (axle,.36,1.36,7.4)]:
        np.testing.assert_allclose(m.bounds,[[-a,b,-a],[a,h,a]],atol=1e-9)
    # Areas of the actual inscribed polygons, not ideal circular sections.
    area = 32*np.sin(np.pi/32)
    socket = .52**2*.54+.91**2*.19
    blank = 1.6**2*.2+.2*(1.6**2+1.6*1.3+1.3**2)/3+1.3**2*.6
    assert shoe.volume == pytest.approx(area*(blank-socket))
    assert liner.volume == pytest.approx(area*(socket+.06*.91**2-.79*(r+.005)**2))
    assert journal.volume == pytest.approx(area*(.75*r*r+.3*.83**2))
    # Inradius beats journal circumradius even at half a facet of rotation.
    bore = np.linalg.norm(liner.vertices[:,[0,2]],axis=1).min()
    shaft = journal.vertices[journal.vertices[:,1]<1.07][:,[0,2]]
    radius = np.linalg.norm(shaft,axis=1)
    assert bore*np.cos(np.pi/64)-radius[radius<.5].max() > .0045


@pytest.mark.parametrize('i,d',list(product(range(4),range(3))))
def test_damage(i,d):
    parts = [m for _,m in nara.bearing()]
    parts[i].apply_translation(.02*np.eye(3)[d])
    with pytest.raises(AssertionError):
        fit(parts,.29)


@pytest.mark.parametrize('r',[.25,.29,.33])
def test_stock(r):
    parts = [m for _,m in nara.bearing(r)]
    fit(parts,r)
    assert all(m.is_volume and m.body_count==1 for m in parts)


def test_motion(tmp_path,monkeypatch):
    assert builder('nara_rinzo') is nara.members
    monkeypatch.setattr(plates,'members',nara.moving)
    path = tmp_path/'trial.glb'
    plates.build(path)
    check(path)


def check(path):
    raw = path.read_bytes()
    end = 20+struct.unpack_from('<I',raw,12)[0]
    doc = json.loads(raw[20:end])
    anim, = doc['animations']
    assert len(anim['channels'])==11
    def data(n):
        acc = doc['accessors'][n]
        view = doc['bufferViews'][acc['bufferView']]
        return np.frombuffer(raw,'<f4',view['byteLength']//4,end+8+view['byteOffset']).reshape(acc['count'],-1).astype(float)
    nodes = doc['nodes']
    roots = doc['scenes'][0]['nodes']
    moved = set()
    for j,(x,z) in enumerate(nara.SITES):
        c = anim['channels'][j]
        assert c['target']['path']=='rotation'
        sampler = anim['samplers'][c['sampler']]
        t = data(sampler['input'])[:,0]
        np.testing.assert_allclose(t,np.linspace(0,8,385))
        q = data(sampler['output'])
        assert not q[:,[0,2]].any()
        np.testing.assert_allclose(np.linalg.norm(q,axis=1),1)
        angle = 2*np.unwrap(np.arctan2(q[:,1],q[:,3]))
        np.testing.assert_allclose(angle,(-1)**j*(np.pi*t/4-np.sin(np.pi*t/4)),atol=4e-7)
        n = c['target']['node']
        assert n in roots
        np.testing.assert_allclose(nodes[n]['translation'],[x,0,z])
        children = nodes[n]['children']
        assert len(children)==2019
        moved.update(children)
        foot = nodes[children[0]]
        assert foot['name'].split('.')[1]=='journal'
        pos = doc['meshes'][foot['mesh']]['primitives'][0]['attributes']['POSITION']
        vertices = data(pos)+foot['matrix'][12:15]
        np.testing.assert_allclose(vertices.mean(0)[[0,2]],0,atol=1e-6)
        assert vertices[:,1].min()==pytest.approx(.31)
    assert len(moved)==22209 and moved.isdisjoint(roots)
