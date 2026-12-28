"""python -m scripts.toshiya_plates [--reload]"""
import sys
import numpy as np
from core.architecture.toshiya import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    COLORS.update(plinth='96907f', shoe='b1a89a', column='bd3925', hashira='bf3724',
                  masu='eeb852', hijiki='bc3520', makito='efc978', kanawa='a44529',
                  paper='fff1c9', rib='b33c1f', crossrib='ae4827', gilt='ffcc61',
                  jewel='f7bc48', bird='ffce48', walk='e1aa70', rail='ca3920',
                  handrail='b42c22', crosshead='af381d', nuki='e58c46', ridge='344459')
    COLORS.update(komisen='ffc444', crest='ffcb54', lotus='ad3523', dais='643521')
    COLORS.update(finger='ef9524',heel='ef9524',land='ae321b',spine='ae321b',
                  bamboo='d19b38',string='29232b',grip='592029',bull='d62518',rice='fff3d3',
                  ink='16212a',deck='aa774c',spire='ffbc35',guide='ba381c',lip='f8bd52')
    path = OUT/'toshiya.glb'
    if '--reload' not in sys.argv:
        export(path, members)
    tri, rgb, roles = reload(path)
    views = [('exterior', [-.75,.55,-1], [0,11,-6], 161, None),
             ('interior', [-1,.31,-.36], [63,3,-10], 10, (0,59)),
             ('section', [-1,0,0], [73,16,-10], 37, (0,72)),
             ('joinery', [.45,.62,-1], [7.2,2.74,-6.4], 1.55, None)]

    def filters(i):
        x,y,z = tri.mean(1).T
        if i == 1:
            return (x>58)&(y<8)&(z<-7)
        if i == 2:
            return x>61
        if i == 3:
            tri[np.isin(roles,['finger','heel']),:,1] += .23
            return (abs(x-7.2)<1.6)&np.isin(roles,['land','spine','finger','heel','stile'])
        return np.ones(len(tri),bool)
    compare('toshiya',tri,rgb,views,filters)


if __name__ == '__main__':
    main()
