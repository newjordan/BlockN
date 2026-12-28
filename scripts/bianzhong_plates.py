"""python -m scripts.bianzhong_plates [--reload]"""
import sys
import numpy as np
from core.architecture import bianzhong
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(bank='968571',kawara='d2942d',ridge='f3b93a',dou='248179',gong='297071',
                  column='ae291b',ang='da4c26',dragon='faac27',eye='16192b',bronze='378876',
                  carrier='c5351c',fork='904026',dog='ffbc24',hide='ffdeb3',lace='f09936',
                  shell='b12317',post='c23514',strap='e19136',capstrap='ffd468',rail='ab2511')
    path = OUT/'bianzhong.glb'
    if '--reload' not in sys.argv:
        export(path,bianzhong.members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.45,.57,-1],[0,10,13],112,None),
             ('interior',[.36,.29,-1],[0,7.5,-6],24,(2,-8)),
             ('section',[-1,.08,0],[0,12,12],72,(0,-.1)),
             ('joinery',[.58,.42,-1],[9.42,8.72,-6.9],3.35,None)]

    def filters(i):
        x,y,z = tri.mean(1).T
        if i==1:
            return (abs(x)<12)&(z<0)&(y<11.7)&~np.isin(roles,['taruki','kawara'])
        if i==2:
            return (x<12)&((roles!='bank')|(x>0))
        if i==3:
            keep = (x>7)&(z<0)&np.isin(roles,['fork','dog','post','dragon','carrier','eye',
                                               'bronze','neck','yoke','strap','capstrap'])
            tri[roles=='dog',:,2] -= .86
            tri[roles=='fork',:,2] += .31*np.sign(z[roles=='fork',None]+6.9)
            return keep
        return np.ones(len(tri),bool)
    compare('bianzhong',tri,rgb,views,filters)


if __name__=='__main__':
    main()
