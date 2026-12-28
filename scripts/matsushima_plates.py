"""python -m scripts.matsushima_plates"""
import numpy as np

from core.architecture.matsushima import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    COLORS.update(plinth='989284', column='b23d24', hashira='b23d24', masu='dda644',
                  hijiki='bc3520', makito='efc978', kanawa='a44529', ari='a44529',
                  paper='fff1c9', rib='b33c1f', crossrib='ae4827', gilt='ffcc61',
                  boss='468b81', dais='943620', altar='ffc653', ridge='e8ba4e', carrier='be5525')
    COLORS.update(sling='d66722',yoke='cf3819',pile='922519',hanger='da4621',
                  cotter='28c6a2',rail='fa4521',picket='b43216',plank='edac63',
                  moss='708255',hip='293344',jewel='ffc555',spire='dc9233')
    path = OUT/'matsushima.glb'
    export(path, members)
    tri, rgb, roles = reload(path)
    views = [('exterior', [.46,.78,-1], [0,3,14], 128, None),
             ('interior', [.22,-.42,-1], [0,8,54], 22, (2,50.6)),
             ('section', [0,0,-1], [0,-.9,16.5], 13, (2,16.5)),
             ('joinery', [.67,.52,-1], [2.55,-1,16.5], 3.2, None)]

    def filters(i):
        x,y,z = tri.mean(1).T
        if i == 1:
            return (z>36)&(tri[:,:,1].min(1)>=1.19)&~np.isin(roles,
                ['kawara','taruki','fascia','board','tie','kingpost','ridgebeam','ridge'])
        if i == 2:
            return (abs(z-16.5)<1)|(roles=='runner')&(abs(x)<3)&(z>0)
        if i == 3:
            keep = (abs(z-16.5)<1)&np.isin(roles,['sling','hanger','cotter'])
            tri[keep&(roles=='cotter'),:,2] -= .88
            tri[keep&(roles=='sling'),:,1] += .42
            return keep
        return np.ones(len(tri),bool)

    compare('matsushima', tri, rgb, views, filters)


if __name__ == '__main__':
    main()
