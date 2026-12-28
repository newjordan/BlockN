"""python -m scripts.kondo_plates"""
import numpy as np

from core.architecture.kondo import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    COLORS.update(plinth='989284', column='b23d24', hashira='b23d24', masu='dda644',
                  hijiki='bc3520', makito='efc978', kanawa='a44529', ari='a44529',
                  paper='fff1c9', rib='b33c1f', crossrib='ae4827', gilt='ffcc61',
                  boss='468b81', dais='943620', altar='ffc653', ridge='e8ba4e', carrier='be5525')
    path = OUT/'kondo.glb'
    export(path, members)
    tri, rgb, roles = reload(path)
    views = [('exterior', [-.55,.3,-1], [0,11,0], 51, None),
             ('interior', [.22,-.42,-1], [0,8,2], 22, (2,-1.4)),
             ('section', [-1,0,0], [0,12,0], 35, (0,-.5)),
             ('joinery', [.65,.38,-1], [2,7.65,-10.9], 4.3, None)]

    def filters(i):
        if i == 1:
            return (tri[:,:,1].min(1) >= 1.19) & ~np.isin(roles, ['kawara','taruki','fascia','board','tie','kingpost','ridgebeam','ridge'])
        if i == 3:
            return np.isin(roles, ['kanawa','komisen','hijiki','strut','column','masu','makito']) & (tri[:,:,2].mean(1)<-9) & (tri[:,:,1].min(1)<9)
        return np.ones(len(tri), bool)

    compare('kondo', tri, rgb, views, filters)


if __name__ == '__main__':
    main()
