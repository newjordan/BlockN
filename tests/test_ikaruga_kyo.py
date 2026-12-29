from collections import Counter
import json
import struct
import numpy as np
import pytest
from core.architecture.ikaruga_kyo import yoke, press, members, garan
from core.architecture.timber_monuments import builder
from scripts import ikaruga_kyo_plates as plates


def fit(cleat,lever,cotter):
    for x in (-.08,.08):
        for parts,depths,levels in [((cleat,lever),(-1.82,-1.38),(-.14,.2)),
                                    ((cleat,cotter),(-1.68,-1.52),(.2,.32-.12*x))]:
            for m in parts:
                for z in depths:
                    for y in levels:
                        assert np.linalg.norm(m.vertices-[x,y,z],axis=1).min()<1e-8


@pytest.mark.parametrize('part',range(3))
@pytest.mark.parametrize('axis',range(3))
def test_damage(part,axis):
    parts = [m for _,m in yoke()]
    fit(*parts)
    parts[part].apply_translation(.04*np.eye(3)[axis])
    with pytest.raises(AssertionError):
        fit(*parts)


def test_stock():
    parts = [m for _,m in yoke()]
    assert all(m.is_volume for m in parts)
    extra = .16*(.74*(.12+.12*.02)-.16*.12)
    assert sum(m.volume for m in parts)==pytest.approx(.32*.34*2.98+.16*.44*.23+extra)


def test_garan():
    assert builder('ikaruga_kyo') is members
    c = Counter(r for r,m in members())
    assert c['platen']==c['washi']==22
    assert c['cotter']==c['lever']==c['cleat']==44
    assert c['indigo']==330 and c['kawara']>10000


def test_impression(tmp_path,monkeypatch):
    def pair():
        for s in (-1,1):
            yield from garan.place(press(),44*s,-6,2+s)
    monkeypatch.setattr(plates,'members',pair)
    path = tmp_path/'pair.glb'
    plates.build(path)
    raw = path.read_bytes()
    end = 20+struct.unpack_from('<I',raw,12)[0]
    doc = json.loads(raw[20:end])
    anim, = doc['animations']
    def read(i):
        view = doc['bufferViews'][doc['accessors'][i]['bufferView']]
        return np.frombuffer(raw,'<f4',view['byteLength']//4,end+8+view['byteOffset'])
    assert len(anim['channels'])==2
    for s,ch in zip((-1,1),anim['channels']):
        node = doc['nodes'][ch['target']['node']]
        sampler = anim['samplers'][ch['sampler']]
        q = read(sampler['output']).reshape(129,4)
        assert np.linalg.norm(q,axis=1)==pytest.approx(np.ones(129))
        assert not q[:,:2].any()
        angle = 2*np.arctan2(q[:,2],q[:,3])
        assert node['translation']==pytest.approx([44*s,0,-6])
        def points(role,ids):
            n, = [doc['nodes'][i] for i in ids if f'.{role}.' in doc['nodes'][i].get('name','')]
            prim = doc['meshes'][n['mesh']]['primitives'][0]
            return read(prim['attributes']['POSITION']).reshape(-1,3)+n['matrix'][12:15]
        pts = points('platen',node['children'])
        fixed = [i for i,n in enumerate(doc["nodes"]) if "mesh" in n and n["matrix"][12]*s>30]
        paper = points("washi",fixed)
        assert paper[:,1].max()==pytest.approx(-.28)
        bottom = pts[pts[:,1]<-.25]
        gap = (np.exp(1j*angle[:,None])*(bottom[:,0]+1j*bottom[:,1])).imag+.28
        assert gap.shape==(129,4) and gap.min()>-1e-6
        assert gap[[0,-1]]==pytest.approx(np.zeros((2,4)),abs=1e-6)
        assert gap[64].min()>.5
