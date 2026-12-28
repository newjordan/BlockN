"""python -m scripts.gakudo_plates [--reload]"""
import sys
import numpy as np
from core.architecture.gakudo import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    COLORS.update(pond="548895", skin="ffe4a7", barrel="bb3219", float="63301e", plinth='96907f', shoe='b1a89a', column='bd3925', hashira='bf3724',
                  masu='eeb852', hijiki='bc3520', makito='efc978', kanawa='a44529',
                  paper='fff1c9', rib='b33c1f', crossrib='e5a540', gilt='ffcc61',
                  jewel='f7bc48', bird='ffce48', walk='e1aa70', rail='ca3920',
                  handrail='b42c22', crosshead='af381d', nuki='e58c46', ridge='344459')
    path = OUT/'gakudo.glb'
    if '--reload' not in sys.argv:
        export(path, members)
    tri, rgb, roles = reload(path)
    views = [('exterior',[.32,.54,-1],[0,7,-6],80,None),
             ('interior',[.45,-.36,-1],[0,5,3],18,(2,-4)),
             ('section',[0,0,-1],[0,11,0],28,(2,-.1)),
             ('joinery',[.58,.58,-1],[0,8.34,0],3.6,None)]

    def filters(i):
        if i==3:
            tri[roles=='rib',:,1] += .42
            return ((roles=='rib') & (abs(tri[:,:,2].mean(1))<.2)) | ((roles=='crossrib') & (abs(tri[:,:,0].mean(1))<1.2))
        if i==1:
            return ~np.isin(roles,['pond','board','joist','bearer','ishi','walk','float','runner','capbeam'])
        return np.ones(len(tri),bool)
    compare('gakudo',tri,rgb,views,filters)


if __name__=='__main__':
    main()
