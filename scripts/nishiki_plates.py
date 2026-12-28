"""python -m scripts.nishiki_plates [--reload]"""
import sys
import numpy as np
from core.architecture import nishiki
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(drop='ba4325',saddle='df983d',lock='19b59c',rail='c04428',deck='d99555',
                  hook='c98444',heel='92522c',cheek='383741',strap='293345',masu='c94627',
                  bronze='ffbf41',roll='667380',tie='e9994c',bracket='f2b44a',rafter='b86330')
    path = OUT/'nishiki.glb'
    if '--reload' not in sys.argv:
        export(path,nishiki.members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[1,.53,-.48],[0,2,0],115,None),
             ('interior',[-1,.22,-.48],[5,5,0],14,(0,0)),
             ('section',[-1,0,0],[1.5,6.8,0],11,(0,1.5)),
             ('joinery',[1,-.55,-.75],[1.5,4.35,-3],2.55,None)]

    def filters(i):
        x,y,z = tri.mean(1).T
        if i==1:
            return tri[:,:,0].max(1)>=0
        if i==2:
            return (tri[:,:,0].min(1)<2.5)&(tri[:,:,0].max(1)>=1.5)
        if i==3:
            keep = (abs(x-1.5)<.5)&(z<0)&np.isin(roles,['drop','saddle','lock'])
            tri[keep&(roles=='drop'),:,1] += .68
            tri[keep&(roles=='lock'),:,0] += .58
            return keep
        return np.ones(len(tri),bool)
    compare('nishiki',tri,rgb,views,filters)


if __name__=='__main__':
    main()
