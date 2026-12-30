"""python -m scripts.kinsol_fir_plates [--reload]"""
import sys
import numpy as np
from core.architecture.kinsol_fir import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(fir='bf7241',drift='ffbd37',girt='873918',brace='de9e50',wind='88431e',
                  bank='958365',pine='164540',spruce='286553',tip='44805c',creek='469baa',
                  stringer='603520',walk='d99e65',rail='47515b',tie='98562d',cleat='a24821')
    name = 'kinsol_fir'
    path = OUT/f'{name}.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,r = reload(path)
    views = [('exterior',[1,.55,-.58],[0,24,18],164,None),
             ('interior',[-1,-.31,-.36],[5,41,0],25,(0,-2)),
             ('section',[1,0,0],[0,25,0],56,None),
             ('joinery',[.69,.56,-1],[.75,27,-5.6],4.6,None)]
    x,y,z = tri.mean(1).T.copy()
    def filters(i):
        if i==3:
            tri[(r=='girt')&(x>0),:,0] += .7
            tri[r=='drift',:,0] += 2.14
            return (abs(x)<1)&(abs(y-27)<3.01)&np.isin(r,['fir','drift','girt'])
        if i==2:
            return (abs(x)<1)&(abs(z)<12)&(r!='wind')
        if i==1:
            return (x<34)&(abs(z)<11)&(y>21)
        return np.ones(len(x),bool)
    compare(name,tri,rgb,views,filters)


if __name__=='__main__':
    main()
