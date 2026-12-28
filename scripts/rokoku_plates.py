"""python -m scripts.rokoku_plates [--reload]"""
import sys
import numpy as np
from core.architecture.rokoku import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    COLORS.update(plinth='96907f', shoe='b1a89a', column='bd3925', hashira='bf3724',
                  masu='eeb852', hijiki='bc3520', makito='efc978', kanawa='a44529',
                  paper='fff1c9', rib='b33c1f', crossrib='ae4827', gilt='ffcc61',
                  jewel='f7bc48', bird='ffce48', walk='e1aa70', rail='ca3920',
                  handrail='b42c22', crosshead='af381d', nuki='e58c46', ridge='344459')
    COLORS.update(copper='b7592b',pan='974025',lip='dc7943',water='3898ae',flow='72dbe2',
                  jet='75cfe5',bronze='437469',boss='dfa337',standard='b43218',drop='b93e23',
                  wedge='ffda44',cotter='278681',staff='faca39',pointer='fb4523',hour='ffcf4a',
                  tick='fff7cf',scale='382729',float='e5b568',crossbar='dfa059',cord='e5bd75')
    path = OUT/'rokoku.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior', [.28,.46,-1], [0,10,0], 80, None),
             ('interior', [-.38,.34,-1], [0,9,-1], 25, None),
             ('section', [0,0,-1], [0,6,-3.9], 22, (2,-3.9)),
             ('joinery', [.7,.38,-1], [3.5,15,0], 6, None)]

    def filters(i):
        x,y,z = tri.mean(1).T
        if i==1:
            return (abs(x)<12)&(y<16.99)&(roles!='column')
        if i==2:
            return np.isin(roles,'leg bearer pan copper lip ear water spout flange flow jet float staff pointer scale seat guide hour tick'.split()) & (abs(x)<10)
        if i==3:
            mask = np.isin(roles,['drop','wedge','cotter','bridge','crossbar','cord','loop','log'])
            tri[roles=='wedge'] += [0,.55,.65]
            tri[roles=='cotter'] += [0,.25,-.65]
            tri[(roles=='bridge')&(z<0)] += [0,0,-.85]
            return mask
        return np.ones(len(tri),bool)
    compare('rokoku',tri,rgb,views,filters)


if __name__ == '__main__':
    main()
