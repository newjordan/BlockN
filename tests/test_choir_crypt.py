import numpy as np
from core.architecture.cathedral import ARCHITECT, BuildDocument, BuildRequest, Cathedral
from core.architecture.compiler import compile_document
from core.architecture.crypt import accessible


def test_crypt_beds_and_descents():
    c = Cathedral(BuildRequest(product='gothic-cathedral',detail='concept',parameters={'crypt':True}))
    c.foundation()
    blocks = compile_document(BuildDocument(ARCHITECT,c.request,c.placements)).scene.blocks
    boxes = np.array([b.mesh.bounds for b in blocks])
    assert accessible(c,boxes)
    steps = [i for i,b in enumerate(blocks) if b.parameters.get('step') == 12]
    assert len(steps)==2
    for i in steps:
        assert not accessible(c,np.delete(boxes,i,axis=0))
        assert not accessible(c,[*boxes,boxes[i]+[0,1,0]])
    chains = {}
    for p,b in zip(c.placements,blocks):
        if b.parameters.get('register') != 'crypt':
            continue
        assert b.mesh.is_volume
        if p.role == 'vault_rib':
            key = tuple(b.parameters['bay']),tuple(b.parameters['octant'])
            chains.setdefault(key,[]).append(b.mesh)
    def bonded(chain):
        return all((np.linalg.norm(a.vertices[:,None]-b.vertices,axis=2).min(axis=1)<1e-5).sum()>=4
                   for a,b in zip(chain,chain[1:]))
    assert len(chains)==72
    for chain in chains.values():
        assert len(chain)==8 and bonded(chain) and not bonded(chain[:3]+chain[4:])


def test_reliquary_rings_and_pilgrim_route():
    from core.architecture.reliquary import procession
    c = Cathedral(BuildRequest(product='gothic-cathedral', detail='concept',
                               parameters={'crypt':True,'reliquary':True}))
    c.foundation()
    blocks = compile_document(BuildDocument(ARCHITECT,c.request,c.placements)).scene.blocks
    boxes = np.array([b.mesh.bounds for b in blocks])
    assert accessible(c,boxes) and procession(c,boxes)
    rings = {}
    for i,b in enumerate(blocks):
        p = b.parameters
        if p.get('register') != 'reliquary':
            continue
        assert b.mesh.is_volume
        if 'ring' in p:
            rings.setdefault((p['bay'],*p['ring']),[]).append(b.mesh.vertices)
        if p.get('step') == 12:
            assert not procession(c,np.delete(boxes,i,axis=0))
    assert len(rings)==42
    for chain in rings.values():
        def intact(parts):
            return all((np.linalg.norm(a[:,None]-b,axis=2).min(axis=1)<1e-5).sum()>=4
                       for a,b in zip(parts,parts[1:]))
        assert len(chain)==13 and intact(chain) and not intact(chain[:6]+chain[7:])
    for x,z in [(8.1,7),(-8.1,7),(0,16.5),(0,18.9)]:
        center = np.array([x,-1 if z==7 else -3,c.cross+z])
        assert not procession(c,[*boxes,[center-.3,center+.3]])
