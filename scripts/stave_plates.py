"""python -m scripts.stave_plates"""
import numpy as np
import trimesh

from core.architecture import BuildRequest
from core.architecture.stave import build_document
from .palace_plates import solid
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def members():
    doc = build_document(BuildRequest(product='stave-church', variant='borgund', detail='presentation',
                                      seed=73, width=22, height=34, depth=40, bays=7))
    for p in doc.placements:
        if p.block_type == 'CYLINDER':
            mesh = trimesh.creation.cylinder(p.dimensions[0]/2, p.dimensions[1], sections=12)
            mesh.apply_transform(trimesh.transformations.rotation_matrix(np.pi/2, [1,0,0]))
            mesh.apply_translation(p.position)
        else:
            mesh = solid(p)
        role = p.parameters.get('construction',p.role).replace(' ', '_')
        COLORS[role] = dict(square_oak_drift='ffc155', pierced_roof_blade='be7242', serpent_braid='ffbe62',
                            vertical_pine_stave='a76337', quarter_purlin='db924a').get(role,bytes(p.material[:3]).hex())
        yield role, mesh


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT/'stave.glb'
    export(path, members)
    tri, rgb, roles = reload(path)
    views = [('exterior', [-.77,.38,-1], [0,14,0], 50, None),
             ('interior', [.23,-.13,-1], [0,13,-3], 27, (2,-10.4)),
             ('section', [0,0,-1], [0,17,0], 38, (2,-4.7)),
             ('joinery', [.62,.4,-1], [0,18.60,-9.886], 1.32, None)]
    def filters(i):
        if i == 1:
            return (abs(tri.mean(1)[:,0])<7) & (tri.mean(1)[:,1]<25)
        if i == 3:
            return np.isin(roles,['pierced_roof_blade','square_oak_drift']) & (tri.mean(1)[:,2]<-9)
        return np.ones(len(tri),bool)
    compare('stave',tri,rgb,views,filters)


if __name__ == '__main__':
    main()
