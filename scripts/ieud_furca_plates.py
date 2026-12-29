"""python -m scripts.ieud_furca_plates [--reload]"""
import sys
import numpy as np
from core.architecture.ieud_furca import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(web='bf4c1a',fork='ffd05b',hill='637952',mast='af592b',band='ffaf41',
                  red='cf3118',brace='eb994a',bronze='e39528',lip='ffd03b',gold='ffbd25',
                  copper='839da2',slate='354057',seam='627288',board='97613f',seat='ffae58',
                  post='ce7735',log='884021',tie='c45321',rafter='d58838',deck='dc893e')
    name = 'ieud_furca'
    path = OUT/f'{name}.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,r = reload(path)
    views = [('exterior',[.48,.32,-1],[0,24,0],145,None),
             ('interior',[-1,.22,-.56],[16,8,0],33,(0,8)),
             ('section',[0,0,-1],[0,30,0],83,(2,0)),
             ('joinery',[.54,1,-.65],[0,34,0],17,None)]
    x,y,z = tri.mean(1).T.copy()
    def filters(i):
        if i==3:
            keep = (y>32)&np.isin(r,['web','fork'])
            tri[keep&(r=='fork'),:,1] += 4
            return keep
        if i==1:
            return (x<25)&~np.isin(r,['slate','seam','hill'])
        if i==2:
            return (z<15)&(r!="tread")
        return np.ones(len(x),bool)
    compare(name,tri,rgb,views,filters)


if __name__=='__main__':
    main()
