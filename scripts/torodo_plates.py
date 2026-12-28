"""python -m scripts.torodo_plates [--reload]"""
import sys
import numpy as np
from core.architecture.torodo import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    COLORS.update(plinth='96907f', shoe='b1a89a', column='bd3925', hashira='bf3724',
                  masu='eeb852', hijiki='bc3520', makito='efc978', kanawa='a44529',
                  paper='fff1c9', rib='b33c1f', crossrib='ae4827', gilt='ffcc61',
                  jewel='f7bc48', bird='ffce48', walk='e1aa70', rail='ca3920',
                  handrail='b42c22', crosshead='af381d', nuki='e58c46', ridge='344459')
    COLORS.update(strap='ae351e',seatpin='ffbf24',headpin='ffbf24',carrier='db8642',
                  lath='93261a',reed='ad4018',silk='fff4ab',tassel='f74719',bronze='468578',
                  deck='b68159',hood='324858',skirt='66382a')
    path = OUT/'torodo.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior', [.42,.52,-1], [0,14,-4], 104, None),
             ('interior', [-.42,-.36,-1], [0,9,0], 17, None),
             ('section', [0,0,-1], [0,17,0], 45, (2,0)),
             ('joinery', [.8,.52,-1], [3.08,12.4,0], 5, None)]

    def filters(i):
        x,y,z = tri.mean(1).T
        if i==1:
            return (abs(x)<13)&(z>-6)&(y>4)&(y<15)
        if i==2:
            return (abs(x)<18)&(abs(z)<5)
        if i==3:
            mask = np.isin(roles,'strap seatpin headpin carrier nuki'.split())&(abs(z)<1)&(y>10)&(y<15)
            mask &= (roles!='strap')&(roles!='seatpin')&(roles!='headpin') | (abs(x-3.08)<1)
            tri[mask&(roles=='strap')&(z<0),:,2] -= .56
            tri[mask&np.isin(roles,['seatpin','headpin']),:,2] -= .84
            return mask
        return np.ones(len(tri),bool)
    compare('torodo',tri,rgb,views,filters)


if __name__ == '__main__':
    main()
