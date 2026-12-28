"""python -m scripts.sanjusangendo_plates [--reload]"""
import sys
import numpy as np
from core.architecture.sanjusangendo import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    COLORS.update(plinth='96907f', shoe='b1a89a', column='bd3925', hashira='bf3724',
                  masu='eeb852', hijiki='bc3520', makito='efc978', kanawa='a44529',
                  paper='fff1c9', rib='b33c1f', crossrib='ae4827', gilt='ffcc61',
                  jewel='f7bc48', bird='ffce48', walk='e1aa70', rail='ca3920',
                  handrail='b42c22', crosshead='af381d', nuki='e58c46', ridge='344459')
    COLORS.update(komisen='ffc444', crest='ffcb54', lotus='ad3523', dais='643521')
    path = OUT/'sanjusangendo.glb'
    if '--reload' not in sys.argv:
        export(path, members)
    tri, rgb, roles = reload(path)
    views = [('exterior', [1,.59,-.54], [0,5,0], 88, None),
             ('interior', [.55,.5,-1], [0,3,1], 15, (2,-3)),
             ('section', [-1,0,0], [0,6,0], 31, (0,1.55)),
             ('joinery', [.4,.37,-1], [0,6.65,-8.32], 4.8, None)]

    def filters(i):
        x,y,z = tri.mean(1).T
        if i == 1:
            return ~np.isin(roles,['taruki','kawara','fascia','ridge']) & (z<7)
        if i == 2:
            return x<6
        if i == 3:
            return (z < -7) & np.isin(roles,['column','masu','hijiki','kanawa','komisen','aisletie'])
        return np.ones(len(tri),bool)
    compare('sanjusangendo',tri,rgb,views,filters)


if __name__ == '__main__':
    main()
