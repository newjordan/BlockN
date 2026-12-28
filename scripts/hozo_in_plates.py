"""python -m scripts.hozo_in_plates [--reload]"""
import sys
import numpy as np
from core.architecture.hozo_in import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    COLORS.update(plinth='96907f', shoe='b1a89a', column='bd3925', hashira='bf3724',
                  masu='eeb852', hijiki='bc3520', makito='efc978', kanawa='a44529',
                  paper='fff1c9', rib='b33c1f', crossrib='ae4827', gilt='ffcc61',
                  jewel='f7bc48', bird='ffce48', walk='e1aa70', rail='ca3920',
                  handrail='b42c22', crosshead='af381d', nuki='e58c46', ridge='344459')
    COLORS.update(side='e9a75c',aze='af5028',case='a32520',altar='422222',
                  stilt='9d4826',leaf='6b251f',spire='edc055',crest='d48826')
    path = OUT/'hozo_in.glb'
    if '--reload' not in sys.argv:
        export(path, members)
    tri, rgb, roles = reload(path)
    views = [('exterior', [-.48,.49,-1], [0,11,-7], 91, None),
             ('interior', [-.43,.78,-1], [0,9,0], 23, (2,-4)),
             ('section', [-1,0,0], [-14,14,-17], 32, (0,-14)),
             ('joinery', [-.7,.56,-1], [-9,11.6,-6], 2.5, None)]

    def filters(i):
        x,y,z = tri.mean(1).T
        if i == 1:
            return (abs(x)<12)&(y<16)&(y>5)
        if i == 2:
            return (x<-5)&(z<-10)
        if i == 3:
            mask = np.isin(roles,['side','aze'])&(x<1)&(x>-12)&(z<1)
            level = np.floor((y-6)/.36)
            tri[mask,:,1] += ((level[mask]-15)*.39)[:,None]
            return mask
        return np.ones(len(tri),bool)
    compare('hozo_in',tri,rgb,views,filters)


if __name__ == '__main__':
    main()
