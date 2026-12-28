"""python -m scripts.suwa_plates"""
import sys
import numpy as np

from core.architecture.suwa import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    COLORS.update(onbashira='c88b51', binding='fac85b', shide='fffbed', trunk='c67e39',
                  shear='975432', drive='ffb222', yoke='187b77', fall='dda23c', sling='dda23c',
                  plinth='989284', column='b23d24', hashira='b23d24', masu='dda644',
                  hijiki='bc3520', makito='efc978', kanawa='a44529', ari='a44529',
                  paper='fff1c9', rib='b33c1f', crossrib='ae4827', gilt='ffcc61',
                  boss='468b81', dais='943620', altar='ffc653', ridge='e8ba4e', carrier='be5525')
    path = OUT/'suwa.glb'
    if '--reload' not in sys.argv:
        export(path, members)
    tri, rgb, roles = reload(path)
    views = [('exterior', [.34,.64,-1], [0,10,-11], 116, None),
             ('interior', [.22,-.42,-1], [22,8,2], 22, (2,-1.4)),
             ('section', [-1,0,0], [-22,12,-14], 80, (0,-22)),
             ('joinery', [.65,.38,-1], [24.95,15,-39], 3.7, None)]

    def filters(i):
        if i == 1:
            return (tri[:,:,1].min(1) >= 1.19) & ~np.isin(roles, ['kawara','taruki','fascia','board','tie','kingpost','ridgebeam','ridge'])
        if i == 3:
            tri[roles=='drive',:,2] -= .95
            return np.isin(roles,['shear','yoke','drive','fall']) & (tri[:,:,2].mean(1)<-37)
        return np.ones(len(tri), bool)

    compare('suwa', tri, rgb, views, filters)


if __name__ == '__main__':
    main()
