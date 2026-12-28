"""python -m scripts.sakudo_plates [--reload]"""
import sys
import numpy as np
from core.architecture.sakudo import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    COLORS.update(rock='706459', standard='b44c29', key='ffc12b', hub='da6d26',
                  flange='efab42', felloe='c37932', journal='354c57', tenon='539f99',
                  pillar='da3121', panel='c33418', deck='c78e58', rail='fabc43',
                  grip='eb992c', line='30221b', kawara='286970', finial='ffc735')
    path = OUT/'sakudo.glb'
    if '--reload' not in sys.argv:
        export(path, members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.55,.29,-1],[0,6,0],99,None),
             ('interior',[.55,.44,-1],[-8,1.8,-4],6,(2,-4.9)),
             ('section',[0,0,-1],[25,4,0],22,(2,-4)),
             ('joinery',[-.76,.4,-1],[23,5,-4],5.7,None)]

    def filters(i):
        x,y,z = tri.mean(1).T
        if i==1:
            return (abs(x+8)<3)&(z<0)&(y<2.8)&~np.isin(roles,["kawara","fascia"])
        if i==2:
            return (z>-5.5)
        if i==3:
            tri[(roles=='key')&(z<-5),:,0] -= 1.4
            tri[(roles=='standard')&(z<-4),:,2] -= 1.6
            return (x>20)&(z<0)&np.isin(roles,'key standard tenon journal hub spoke flange felloe'.split())
        return np.ones(len(tri),bool)
    compare('sakudo',tri,rgb,views,filters)


if __name__=='__main__':
    main()
