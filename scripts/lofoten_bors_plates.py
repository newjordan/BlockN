"""python -m scripts.lofoten_bors_plates [--reload]"""
import sys
import numpy as np
from core.architecture.lofoten_bors import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(sea='276079',snow='eff8fc',frost='ccdeee',red='ac3427',ochre='df8428',
                  light='ffbf58',trim='fff4dc',leg='b67442',cod='ecbf85',deck='967556',
                  pine='d69154',floor='d5a266',cap='df8f41',heel='924226',key='25848e')
    name = 'lofoten_bors'
    path = OUT/f'{name}.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,r = reload(path)
    x,y,z = (tri.min(1)+tri.max(1)).T/2
    views = [('exterior',[.39,.52,-1],[0,8,0],154,None),
             ('interior',[.55,.29,-1],[0,25,7],26,None),
             ('section',[0,0,-1],[0,16,12],41,None),
             ('joinery',[1,.58,-.53],[0,9.86,-30],4.1,None)]

    def filters(i):
        if i==3:
            mask = np.isin(r,['heel','cap','key'])&(abs(x)<1)&(abs(tri[:,:,2]+30).max(1)<2.01)&~(((r=="cap")&(z<-31))|((r=="heel")&(z>-29)))
            tri[r=='cap',:,1] += .86
            tri[r=='key',:,1] += 1.96
            return mask
        if i==2:
            return (tri[:,:,2].min(1)<12.3)&(tri[:,:,2].max(1)>11.7)&(abs(x)<22)
        if i==1:
            return (abs(x)<6.2)&(z>1)&(z<14)&(y>16)&((x<1)|(y<28)|(r=='pine'))
        return np.ones(len(x),bool)
    compare(name,tri,rgb,views,filters)


if __name__=='__main__':
    main()
