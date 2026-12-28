"""python -m scripts.shoro_plates [--reload]"""
import sys
import numpy as np
from core.architecture.hakama_shoro import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    COLORS.update(bronze='42736a', boss='b69549', target='d59337', eye='47857d',
                  bridge='b05532', key='ffba32', skirt='472b24', log='b98043',
                  loop='ffe2a0', sling='ffe2a0', rail='b5351b', makito='dc6030')
    path = OUT/'shoro.glb'
    if '--reload' not in sys.argv:
        export(path, members)
    tri, rgb, roles = reload(path)
    views = [('exterior',[.52,.31,-1],[0,12,0],46,None),
             ('interior',[.23,.12,-1],[3,13,0],15,(2,-2.3)),
             ('section',[0,0,-1],[0,12,0],38,(2,.05)),
             ('joinery',[.65,.45,-1],[0,16.4,0],5,None)]

    def filters(i):
        if i==3:
            tri[(roles=='bridge') & (tri[:,:,2].mean(1)<0),:,2] -= .6
            tri[roles=='eye',:,1] += 1.42
            tri[roles=='key',:,2] -= 1.8
            return np.isin(roles,['bridge','eye','key'])
        return np.ones(len(tri),bool)
    compare('shoro',tri,rgb,views,filters)


if __name__=='__main__':
    main()
