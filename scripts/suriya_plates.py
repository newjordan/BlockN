"""python -m scripts.suriya_plates [--reload]"""
import sys
import numpy as np
from core.architecture.suriya import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    COLORS.update(plinth='96907f', shoe='b1a89a', column='bd3925', hashira='bf3724',
                  masu='eeb852', hijiki='bc3520', makito='efc978', kanawa='a44529',
                  paper='fff1c9', rib='b33c1f', crossrib='ae4827', gilt='ffcc61',
                  jewel='f7bc48', bird='ffce48', walk='e1aa70', rail='ca3920',
                  handrail='b42c22', crosshead='af381d', nuki='e58c46', ridge='344459')
    COLORS.update(fork='bf471e',stub='e2ad6b',journal='468880',lock='ffd234',
                  lever='da932f',shoe='81392c',bed='aa482e',woodcut='392c26',
                  platen='dfb480',slide='efae44',lip='388885',folio='86402c')
    path = OUT/'suriya.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior', [.27,.49,-1], [0,10,1], 98, None),
             ('interior', [-.52,.55,-1], [0,4,0], 23, None),
             ('section', [0,0,-1], [0,3.5,4], 5, (2,4)),
             ('joinery', [-.75,.64,-1], [-.92,3.78,0], 2.6, None)]

    def filters(i):
        x,y,z = tri.mean(1).T
        if i==1:
            return (abs(x)<12)&(y<7)&(z>-7.5)
        if i==2:
            return (abs(x)<2.6)&(abs(z-4)<2)&(y<6)
        if i==3:
            mask = np.isin(roles,'lever fork lock stub journal'.split())&(abs(z)<1)&(tri[:,:,0].min(1)>-1.6)&(tri[:,:,0].max(1)<2.6)
            for role,d in [('fork',.34),('stub',.52),('lock',.52)]:
                sel = mask&(roles==role)
                tri[sel,:,2] += np.sign(z[sel,None])*d
            tri[mask&(roles=='lock')] += [.35,0,0]
            return mask
        return np.ones(len(tri),bool)
    compare('suriya',tri,rgb,views,filters)


if __name__ == '__main__':
    main()
