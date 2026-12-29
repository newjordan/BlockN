"""python -m scripts.bhaktapur_dabali_plates [--reload]"""
import sys
import numpy as np
from core.architecture.bhaktapur_dabali import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(drawbar='ad512b',axletree='e59648',tusk='19b899',gold='ffca40',red='c32a20',
                  blue='224a85',brick='ac6342',kawara='82422f',jali='412123',post='ab4524',felloe='522619')
    COLORS.update(shoe="a35324",capital="a35324",bolt="19b899",tundal="c97c3d",petal="bf3018",tile="a94123",pier="84281e",court="c79972")
    name = "bhaktapur_dabali"
    path = OUT/f'{name}.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,r = reload(path)
    views = [('exterior',[.93,.48,-1],[0,15,26],126,None),
             ('interior',[.23,.27,-1],[0,16,0],46,(2,-5)),
             ('section',[-1,0,0],[0,20,26],114,(0,0)),
             ('joinery',[1,.48,-.68],[0,14.5,-13.5],11,None)]
    x,y,z = tri.mean(1).T.copy()
    def filters(i):
        if i==3:
            tri[r=='shoe',:,1] -= 1.35
            tri[r=='capital',:,1] += 1.35
            tri[r=='bolt',:,0] += 2.2
            return np.isin(r,['bolt','tundal','capital','shoe','petal','gold']) & (abs(x)<1)&(z<-11)&(z>-16)&(y>10.9)&(y<18.1)
        if i==1:
            return z<17
        return np.ones(len(x),bool)
    compare(name,tri,rgb,views,filters)


if __name__=='__main__':
    main()
