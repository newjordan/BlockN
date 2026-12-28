"""python -m scripts.thingvellir_plates [--reload]"""
import sys
import numpy as np
from core.architecture.thingvellir import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(field='655d47',grass='899947',moss='707f36',sod='97a252',peat='705337',
                  tar='322126',paint='b43012',gold='ffc141',cruck='ca7641',collar='80412c',
                  tusk='ffbd27',blade='9e502f',bench='a5582e',verge='d99145',light='ffe697')
    path = OUT/'thingvellir.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.44,.55,-1],[0,10,0],177,None),
             ('interior',[.37,.35,-1],[0,13,3],42,None),
             ('section',[0,0,-1],[0,17,0],49,None),
             ('joinery',[.62,.35,-1],[8.45,8,0],4.8,None)]
    x,y,z = tri.mean(1).T/1.7
    def filters(i):
        if i==1:
            return (abs(x)<10)&((z>0)|((z>-.45)&~np.isin(roles,['bench','board'])))&~np.isin(roles,['grass','sod','moss','bark','purlin','peat','light'])
        if i==2:
            return (abs(x)<11.3)&(((z>0.01)&(z<3))|((abs(z)<.5)&np.isin(roles,['cruck','blade','collar','tusk','ishi']))|np.isin(roles,['purlin','bark']))
        if i==3:
            keep = (abs(z)<.5)&np.isin(roles,['collar','cruck','tusk'])
            tri[:] /= 1.7
            tri[roles=='tusk',:,1] += 1.32
            tri[roles=='cruck',:,2] += 1.16
            return keep
        return np.ones(len(tri),bool)
    compare('thingvellir',tri,rgb,views,filters)


if __name__=='__main__':
    main()
