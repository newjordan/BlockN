"""python -m scripts.yumiba_plates [--reload]"""
import sys
import numpy as np
from core.architecture import yumiba
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(bull='ed3012',ink='162335',paper='fffbe1',stave='df9c53',lid='c55b23',
                  socket='419686',pivot='d99b50',cotter='ffce15',arbor='933622',
                  standard='b92d16',brace='a8512a',pier='93351f',shoulder='d68238')
    path = OUT/'yumiba.glb'
    if '--reload' not in sys.argv:
        export(path,yumiba.members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.53,.53,1],[0,14,-8],192,None),
             ('interior',[.31,.45,1],[0,13,-13],37,None),
             ('section',[1,.02,0],[0,8,-14],53,None),
             ('joinery',[.6,.55,1],[2.5,14,-32],6.6,None)]

    def filters(i):
        x,y,z = tri.mean(1).T
        if i==1:
            return (abs(x)<24)&(z<5)&(y<17.8)
        if i==2:
            return (x>=-2)&(x<4.7)
        if i==3:
            keep = (abs(x-2.5)<2)&np.isin(roles,['pivot','arbor','lid','shoulder','cotter','socket'])
            tri[roles=='cotter',:,0] += 1.55
            tri[roles=='socket',:,0] -= 1.35
            tri[(roles=='lid')&(y>13.5),:,1] += 1.5
            return keep
        return np.ones(len(tri),bool)
    compare('yumiba',tri,rgb,views,filters)


if __name__=='__main__':
    main()
