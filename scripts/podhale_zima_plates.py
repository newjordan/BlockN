"""python -m scripts.podhale_zima_plates [--reload]"""
import sys
import numpy as np
from core.architecture.podhale_zima import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(snow='d3e7ea',ice='6788a3',slate='40516c',pine='9e4722',honey='e59646',
                  ray='fff2b3',trim='8e281c',horn='ffcb44',red='d32c19',lace='ffda65',glass='267891',
                  king='ce7033',valley='a53723',shoe='c55023',key='ffcb34',ridge='dd9954',
                  collar='ffc750',rafter='edbf7c',deck='d7ba90',seat='ac3729',spire='ffce35')
    path = OUT/'podhale_zima.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.59,.61,-1],[0,17,0],120,None),
             ('interior',[.32,.36,-1],[0,18,-12],52,(2,-17)),
             ('section',[0,0,-1],[0,19,0],102,(2,-2.6)),
             ('joinery',[1,.62,-.52],[0,35.7,-7.5],6.8,None)]
    x,y,z = tri.mean(1).T
    def filters(i):
        if i==1:
            return (roles=="deck") | ((abs(x)<16)&(z<1)&~np.isin(roles,["snow","ice","slate"])&((roles!="ridge")|(tri[:,:,0].max(1)<=15)&(tri[:,:,0].min(1)>=-15)))
        if i==2:
            return (z<-.1)|(roles=='deck')
        if i==3:
            keep = (abs(x)<1)&(tri[:,:,2].max(1)<=-5)&(tri[:,:,2].min(1)>=-10)&np.isin(roles,['ridge','shoe','key'])
            tri[keep&(roles=='shoe')] -= [0,1.85,0]
            tri[keep&(roles=='key')] += [1.35,.55,.567]
            return keep
        return np.ones(len(tri),bool)
    compare('podhale_zima',tri,rgb,views,filters)


if __name__=='__main__':
    main()
