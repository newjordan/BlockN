"""python -m scripts.phoenix_plates [--reload]"""
import sys
import numpy as np
from core.architecture.phoenix import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    COLORS.update(plinth='96907f', shoe='b1a89a', column='bd3925', hashira='bf3724',
                  masu='eeb852', hijiki='bc3520', makito='efc978', kanawa='a44529',
                  paper='fff1c9', rib='b33c1f', crossrib='ae4827', gilt='ffcc61',
                  jewel='f7bc48', bird='ffce48', walk='e1aa70', rail='ca3920',
                  handrail='b42c22', crosshead='af381d', nuki='e58c46', ridge='344459')
    path = OUT/'phoenix.glb'
    if '--reload' not in sys.argv:
        export(path, members)
    tri, rgb, roles = reload(path)
    views = [('exterior', [.36,.52,-1], [0,6,1], 105, None),
             ('interior', [.46,.65,-1], [38,5,-2], 19, (2,-5)),
             ('section', [-1,0,0], [0,10,10], 52, (0,-.25)),
             ('joinery', [.55,.35,-1], [39.1,10,-3.5], 2.9, None)]

    def filters(i):
        if i==1:
            return (tri[:,:,0].mean(1)>25) & ~np.isin(roles,['taruki','kawara','ridge','fascia','jewel'])
        if i==2:
            return tri[:,:,0].mean(1)<12
        if i==3:
            return (tri[:,:,2].mean(1)>-4) & (tri[:,:,0].mean(1)>36.6) & np.isin(roles,['hashira','nuki','kusabi','masu','hijiki','headplate','hammer'])
        return np.ones(len(tri),bool)
    compare('phoenix',tri,rgb,views,filters)


if __name__ == '__main__':
    main()
