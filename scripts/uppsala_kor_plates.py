"""python -m scripts.uppsala_kor_plates [--reload]"""
import sys
import numpy as np
from core.architecture.uppsala_kor import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(red='a5261d',amber='ffb442',gold='ffca51',tin='92aeba',silver='ebf4ff',
                  slate='225268',snow='84adbf',ridge='e99033',bed='783522',wedge='ed4a19',
                  shoe='da8a35',floor='e4b474',table='99562d',rack='c08946',stop='219997',
                  leather='882033',hashira='b46031',rafter='ac5421')
    path = OUT/'uppsala_kor.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.49,.44,-1],[0,26,18],151,None),
             ('interior',[1,.57,-.39],[0,20,17],59,None),
             ('section',[0,0,-1],[0,30,0],67,None),
             ('joinery',[.62,.52,-1],[0,5.6,3],6.6,None)]
    x,y,z = tri.mean(1).T
    def filters(i):
        if i==1:
            return (abs(x)<11.75)&(y<40)&((x<1)|(y<4.01)|(z>23))
        if i==2:
            return (abs(x)<13)&(((abs(z-3)<=2)&(y>=4)&(y<7))|((tri[:,:,2].min(1)<4.3)&(tri[:,:,2].max(1)>2.8)))
        if i==3:
            keep = (abs(x)<1.5)&(abs(z-3)<2.1)&np.isin(roles,["bed","leg","shoe","wedge","floor","leather","table","rack","stop"])
            tri[keep&(roles=='wedge')] -= [0,0,1.25]
            tri[keep&np.isin(roles,['floor','shoe','leather','rack','table','stop'])] += [0,.5,0]
            tri[keep&(roles=='stop')] += [0,.25,.7]
            tri[keep&(roles=='rack')] += [0,.55,0]
            return keep
        return np.ones(len(x),bool)
    compare('uppsala_kor',tri,rgb,views,filters)


if __name__=='__main__':
    main()
