"""python -m scripts.nias_bawomataluo_plates [--reload]"""
import sys
import numpy as np
from core.architecture.nias_bawomataluo import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(earth='626644',reed='b77b36',straw='cf9651',east='f78922',west='b83e1c',drift='14f6ca',
                  palm='584335',fibre='74533b',red='bd341b',ochre='ffb325',rail='432321',
                  gableboard='733625',raker='c36933',key='ffc331',sleeper='733824',
                  floor='cb9074',verge='b43c20',principal='ae5827',pile='503126')
    path = OUT/'nias_bawomataluo.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.39,.59,-1],[0,11,-4],159,None),
             ('interior',[-1,.27,.32],[24,12,-74],16,None),
             ('section',[1,0,0],[21,8.5,-74],21,None),
             ('joinery',[-1,.36,-.53],[15,3.5,-74],4.4,None)]

    def filters(i):
        x,y,z = tri.mean(1).T
        local = (abs(z+74)<6.9)&(x>=13)&(x<30)&(roles!='earth')
        if i==1:
            return local&(x>19)&(y>=7.3)&~np.isin(roles,['reed','straw'])
        if i==2:
            return local&((abs(x-21)<1.55)|(roles=="joist"))
        if i==3:
            keep = local&(x<16)&np.isin(roles,['east','west','drift'])
            tri[keep&(roles=='east'),:,0] += .8
            tri[keep&(roles=='west'),:,0] -= .8
            tri[keep&(roles=='drift'),:,0] -= 2.1
            return keep
        return np.ones(len(tri),bool)
    compare('nias_bawomataluo',tri,rgb,views,filters)


if __name__=='__main__':
    main()
