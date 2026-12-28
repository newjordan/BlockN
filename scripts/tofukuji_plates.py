"""python -m scripts.tofukuji_plates [--reload]"""
import sys
import numpy as np
from core.architecture.tofukuji import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    COLORS.update(plinth='96907f', shoe='b1a89a', column='bd3925', hashira='bf3724',
                  masu='eeb852', hijiki='bc3520', makito='efc978', kanawa='a44529',
                  paper='fff1c9', rib='b33c1f', crossrib='ae4827', gilt='ffcc61',
                  jewel='f7bc48', bird='ffce48', walk='e1aa70', rail='ca3920',
                  handrail='b42c22', crosshead='af381d', nuki='e58c46', ridge='344459')
    COLORS.update(ray='d78543',jaw='b63521',drawkey='ffcd43',bolster='893820',
                  pile='9e4827',girder='ab4121',stream='407d80',paving='e2b079',
                  spindle='b74624',terrace='aa967c',tatami='cebb78')
    path = OUT/'tofukuji.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior', [.42,.54,-1], [0,15,0], 155, None),
             ('interior', [-1,.22,-.35], [0,23,0], 13, None),
             ('section', [0,0,-1], [0,13,0], 39, (2,0)),
             ('joinery', [.66,.44,-1], [.25,14.45,-1.6], 4.8, None)]

    def filters(i):
        x,y,z = tri.mean(1).T
        if i==1:
            return (x>-5)&(abs(z)<3)&(y>20)&(roles!="girder")
        if i==2:
            return abs(z)<3
        if i==3:
            mask = (z<0)&(z>-3)&(abs(x)<6)&np.isin(roles,['ray','jaw','drawkey','bolster'])
            tri[mask&(roles=='jaw')&(z<-1.6),:,2] -= .52
            tri[mask&(roles=='drawkey'),:,2] -= 1.05
            return mask
        return np.ones(len(tri),bool)
    compare('tofukuji',tri,rgb,views,filters)


if __name__ == '__main__':
    main()
