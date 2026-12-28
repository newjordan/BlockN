"""python -m scripts.bunraku_plates [--reload]"""
import sys
import numpy as np
from core.architecture.bunraku import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    COLORS.update(plinth='96907f', shoe='b1a89a', column='bd3925', hashira='bf3724',
                  masu='eeb852', hijiki='bc3520', makito='efc978', kanawa='a44529',
                  paper='fff1c9', rib='b33c1f', crossrib='ae4827', gilt='ffcc61',
                  jewel='f7bc48', bird='ffce48', walk='e1aa70', rail='ca3920',
                  handrail='b42c22', crosshead='af381d', nuki='e58c46', ridge='344459')
    COLORS.update(sky='213f68',moon='ffdc65',pine='158578',silk='d69753',dog='ffcc4c',
                  grip='e83b24',ram='d88636',guide='86352a',curtain='a52527',deck='d29655',
                  blind='276675',pillar='b72b1c',gallerypost='bb351d',seat='ce874b',
                  lift='ffd782',turntable='efb86e',track='bc3622',picket='dd9b52')
    path = OUT/'bunraku.glb'
    if '--reload' not in sys.argv:
        export(path, members)
    tri, rgb, roles = reload(path)
    views = [('exterior', [-.51,.39,-1], [0,14,0], 74, None),
             ('interior', [.46,.36,-1], [0,7,3], 36, (2,-8)),
             ('section', [0,0,-1], [0,14,0], 59, (2,0)),
             ('joinery', [.58,.32,-1], [8,2,0], 4.4, None)]

    def filters(i):
        x,y,z = tri.mean(1).T
        if i == 1:
            return y<16
        if i == 3:
            tri[roles=='dog'] += [0,0,-1.3]
            tri[roles=='grip'] += [0,0,-1.3]
            return np.isin(roles,['ram','guide','dog','grip']) & (abs(x-8)<.5)
        return np.ones(len(tri),bool)
    compare('bunraku',tri,rgb,views,filters)


if __name__ == '__main__':
    main()
