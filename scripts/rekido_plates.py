"""python -m scripts.rekido_plates [--reload]"""
import sys
import numpy as np
from core.architecture.rekido import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    COLORS.update(plinth='96907f', shoe='b1a89a', column='bd3925', hashira='bf3724',
                  masu='eeb852', hijiki='bc3520', makito='efc978', kanawa='a44529',
                  paper='fff1c9', rib='b33c1f', crossrib='ae4827', gilt='ffcc61',
                  jewel='f7bc48', bird='ffce48', walk='e1aa70', rail='ca3920',
                  handrail='b42c22', crosshead='af381d', nuki='e58c46', ridge='344459')
    COLORS.update(limb='194356',radius='b62d1c',graduation='ffdc64',index='fff7aa',
                  alidade='ce4424',vernier='448a88',drawpeg='ffe85c',heel='c88c43',
                  shoe='753629',eye='ffba37',bench='e6ab66',pillar='ad3422',boss='d99628')
    path = OUT/'rekido.glb'
    if '--reload' not in sys.argv:
        export(path, members)
    tri, rgb, roles = reload(path)
    views = [('exterior', [-.35,.42,-1], [0,15,0], 82, None),
             ('interior', [.46,.34,-1], [0,10,0], 25, (2,-6)),
             ('section', [0,0,-1], [0,11,0], 33, (2,-2)),
             ('joinery', [.5,.28,-1], [3.6,12.7,0], 4.8, None)]

    def filters(i):
        x,y,z = tri.mean(1).T
        if i in (1,2):
            return abs(x)<15.1
        if i == 3:
            tri[roles=='drawpeg'] += [0,0,-1.52]
            tri[roles=='heel'] += [0,0,.55]
            return np.isin(roles,['drawpeg','shoe','heel','alidade','limb','graduation','index','vernier','sight']) & (abs(x)<10)
        return np.ones(len(tri),bool)
    compare('rekido',tri,rgb,views,filters)


if __name__ == '__main__':
    main()
