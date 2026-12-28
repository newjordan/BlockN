"""python -m scripts.uji_plates [--reload]"""
import sys
import numpy as np
from core.architecture.uji import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    COLORS.update(river='40888f', archrib='bd5225', saddle='ffbe41', loftpost='ba321e',
                  plinth='96907f', shoe='b1a89a', column='bd3925', hashira='bf3724',
                  masu='eeb852', hijiki='bc3520', makito='efc978', kanawa='a44529',
                  paper='fff1c9', rib='b33c1f', crossrib='ae4827', gilt='ffcc61',
                  jewel='f7bc48', bird='ffce48', walk='e1aa70', rail='ca3920',
                  handrail='b42c22', crosshead='af381d', nuki='e58c46', ridge='344459')
    path = OUT/'uji.glb'
    if '--reload' not in sys.argv:
        export(path, members)
    tri, rgb, roles = reload(path)
    views = [('exterior',[.32,.46,-1],[0,9,0],128,None),
             ('interior',[.25,.36,-1],[0,6,0],19,(2,-4)),
             ('section',[0,.08,-1],[32,6,0],54,(2,0)),
             ('joinery',[.6,.64,-1],[30.8,3.75,0],5.8,None)]

    def filters(i):
        if i==1:
            return ~np.isin(roles,['kawara','taruki','fascia'])
        if i==3:
            tri[roles=='saddle',:,1] += .64
            return np.isin(roles,['archrib','saddle']) & (abs(tri[:,:,0].mean(1)-30.8)<2)
        return np.ones(len(tri),bool)
    compare('uji',tri,rgb,views,filters)


if __name__=='__main__':
    main()
