"""python -m scripts.miyajima_plates [--reload]"""
import sys
import numpy as np
from core.architecture.miyajima import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    COLORS.update(dict.fromkeys('porch hashira post outrigger shimaki tie rail beam newel brace yoke strut'.split(), 'df4021'))
    COLORS.update(water='49969c', deck='dfa876', bark='544137', kasagi='202635',
                  handrail='411d19', panel='fff3d9', lattice='c84525', gilt='ffcc59',
                  katsuogi='edb961', chigi='ffda85', guide='a74621', cheek='cf6230', stop='18bfa6', eye='f9ba56', horn='d68e40', head='e98842', hinoki='ffdd98', lath='ffaf59', pile='ae643e', capbeam='ce9264')
    path = OUT/'miyajima.glb'
    if '--reload' not in sys.argv:
        export(path, members)
    tri, rgb, roles = reload(path)
    views = [('exterior', [.35,.72,-1], [0,6,-6], 152, None),
             ('interior', [-.7,.54,-1], [28,12,20], 43, None),
             ('section', [0,0,-1], [0,14,20], 85, (2,20)),
             ('joinery', [1,.6,-.67], [6.9,.48,19], 3.1, None)]
    x,y,z = tri.mean(1).T

    def filters(i):
        if i == 1:
            return (x>18)&(z>11)&(x<39)&(z<31)&~np.isin(roles,['kawara','taruki','lath','fascia'])
        if i == 2:
            return (z>=20)&(z<31)&(abs(x)<40)
        if i == 3:
            keep = (abs(x-6.9)<1)&(abs(z-19)<1)&np.isin(roles,'guide cheek head stop horn eye'.split())
            tri[keep&(roles=='stop'),:,0] += 1.04
            tri[keep&(roles=='head'),:,1] += .42
            return keep
        return np.ones(len(tri), bool)
    compare('miyajima', tri, rgb, views, filters)


if __name__ == '__main__':
    main()
