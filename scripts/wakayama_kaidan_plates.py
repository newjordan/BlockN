"""python -m scripts.wakayama_kaidan_plates [--reload]"""
import sys
import numpy as np
from core.architecture.wakayama_kaidan import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(heel='ce6724',toe='1a9691',key='ffca32',scarlet='c73516',gold='ffbe41',
                  lamp='ffdb82',pale='c14a20',pile='954426',tie='bc672a',masu='db501a',
                  hijiki='179488',makito='eabb59',brace='bb6938',packer='a86e3b')
    path = OUT/'wakayama_kaidan.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.48,.39,-1],[0,48,32],135,None),
             ('interior',[-1,.68,-.62],[0,11,0],32,(2,-2.7)),
             ('section',[0,0,-1],[0,11,0],29,(2,-1)),
             ('joinery',[-.38,.43,-1],[-3,8.44,-3],6.8,None)]
    x,y,z = tri.mean(1).T
    span = (abs(tri[:,:,0]).max(1)<=12.001)&(abs(tri[:,:,2]).max(1)<5)
    def filters(i):
        if i==1:
            return span&(y<19)&~np.isin(roles,['kawara','taruki','ridge','fascia','masu','makito','hijiki','floor','board','keta','plaster','renji'])
        if i==2:
            return span
        if i==3:
            keep = (abs(z+3)<.55)&np.isin(roles,['heel','toe','key'])
            tri[keep&(roles=='toe')] += [0,1,0]
            tri[keep&(roles=='key')] += [0,.4,-1.45]
            return keep
        return np.ones(len(tri),bool)
    compare('wakayama_kaidan',tri,rgb,views,filters)


if __name__=='__main__':
    main()
