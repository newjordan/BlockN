"""python -m scripts.tenmon_plates [--reload]"""
import sys
import numpy as np
from core.architecture.tenmon import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    COLORS.update(plinth='96907f', shoe='b1a89a', column='bd3925', hashira='bf3724',
                  masu='eeb852', hijiki='bc3520', makito='efc978', kanawa='a44529',
                  paper='fff1c9', rib='b33c1f', crossrib='ae4827', gilt='ffcc61',
                  jewel='f7bc48', bird='ffce48', walk='e1aa70', rail='ca3920',
                  handrail='b42c22', crosshead='af381d', nuki='e58c46', ridge='344459')
    COLORS.update(meridian='bd371c',parallel='c88b3a',degree='ffde75',equator='203c51',
                  journal='86261d',bush='458180',washer='d59d44',key='ffe378',
                  standard='a52d1d',yoke='65241e',hub='ffbd37',cheek='cc7140',tip='a5482c')
    path = OUT/'tenmon.glb'
    if '--reload' not in sys.argv:
        export(path, members)
    tri, rgb, roles = reload(path)
    views = [('exterior', [-.32,.42,-1], [0,16,0], 75, None),
             ('interior', [-.52,.55,-1], [0,16,0], 19, (2,-2)),
             ('section', [-1,0,0], [0,13,0], 31, (0,0)),
             ('joinery', [.75,.22,-1], [0,10.5,-7.8], 4.8, None)]

    def filters(i):
        x,y,z = tri.mean(1).T
        if i in (1,2):
            return abs(x)<12
        if i == 3:
            mask = np.isin(roles,['journal','rootpin','tip','cheek','key','washer','bush','yoke'])&(z<0)
            tri[roles=='key'] += [1.15,.5,-.36]
            for role,offset in [('washer',.46),('tip',1),('cheek',.75),('key',.75)]:
                tri[roles==role] += np.array([0,-.574,-.819])*offset
            return mask
        return np.ones(len(tri),bool)
    compare('tenmon',tri,rgb,views,filters)


if __name__ == '__main__':
    main()
