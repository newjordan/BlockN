"""python -m scripts.hue_nhac_plates [--reload]"""
import sys
import numpy as np
from core.architecture.hue_nhac import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(tie='a33214',jack='f19532',dog='025957',lacquer='bd141a',queen='c92311',
                  gold='ffca43',jade='096455',gilt='cc7214',amber='ffb52f',clay='cb5816',
                  roll='ffdb65',ridge='097465',pond='468697',pink='f87597',ivory='fff7da',
                  collar='e66512',seat='f9b468')
    name = 'hue_nhac'
    path = OUT/f'{name}.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,r = reload(path)
    views = [('exterior',[.47,.59,-1],[0,7,0],121,None),
             ('interior',[.23,.24,-1],[0,13,15],37,None),
             ('section',[0,0,-1],[0,14,0],38,None),
             ('joinery',[.5,.63,-1],[8,18.65,0],6,None)]
    x,y,z = tri.mean(1).T.copy()
    def filters(i):
        if i==3:
            tri[r=='jack',:,1] += 1.15
            tri[r=='dog',:,2] -= 1.35
            return np.isin(r,['jack','tie','dog'])&(x>0)&(x<16)&(abs(z)<1)
        if i==1:
            return (z>5)&(abs(x)<16)&~((y>18)&np.isin(r,['amber','clay','jade','roll','ridge']))&(r!='sill')
        if i==2:
            return (abs(z)<1.2)&(abs(x)<16)&((y>15)|(abs(x)<15.8))
        return np.ones(len(x),bool)
    compare(name,tri,rgb,views,filters)


if __name__=='__main__':
    main()
