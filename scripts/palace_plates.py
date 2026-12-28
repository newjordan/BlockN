"""python -m scripts.palace_plates"""
import numpy as np
import trimesh

from core.architecture import BuildRequest
from core.architecture.chinese import build_document
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def solid(p):
    if p.block_type == 'CUBE':
        return trimesh.creation.box(p.dimensions).apply_translation(p.position)
    assert p.block_type == 'MESH'
    v = np.array(p.parameters['vertices']) * p.dimensions + p.position
    return trimesh.Trimesh(v, p.parameters['faces'], process=False)


def members():
    doc = build_document(BuildRequest(product='chinese-palace-hall', detail='standard', seed=73))
    center = next(p.parameters['set'] for p in doc.placements if p.parameters.get('name') == 'ludou' and abs(p.position[0]) < .01 and p.position[2] < -8)
    for p in doc.placements:
        role = p.parameters.get('name', p.role)
        COLORS[role] = dict(gong='bf4332', qiao='318981', shengdou='ffc153', sandou='ffbd53',
                            ludou='cd7629', boss='ffdc76', throne='ffc746').get(role, bytes(p.material[:3]).hex())
        if p.parameters.get('set') == center:
            COLORS['detail_'+role] = COLORS[role]
            role = 'detail_'+role
        yield role, solid(p)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT/'palace.glb'
    export(path, members)
    tri, rgb, roles = reload(path)
    views = [('exterior', [-.51,.32,-1], [0,9,0], 63, None),
             ('interior', [.18,-.26,-1], [0,5,2], 15, (2,-1)),
             ('section', [-1,0,0], [0,10,0], 31, (0,-.2)),
             ('joinery', [.62,.45,-1], [0,7.35,-9.45], 1.85, None)]
    def filters(i):
        x, y, z = tri.mean(1).T
        if i == 1:
            return (abs(x)<8) & (y<9) & (z<10) & ((y>1.18) | (roles=="terrace_paving"))
        if i == 3:
            return np.char.startswith(roles, 'detail_')
        return np.ones(len(tri), bool)
    compare('palace', tri, rgb, views, filters)


if __name__ == '__main__':
    main()
