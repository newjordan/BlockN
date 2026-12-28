"""python -m scripts.ieud_plates [--reload]"""
import sys
import numpy as np
from core.architecture.ieud import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(ash='705449',bark='533c35',slate='384350',gold='ffc358',bronze='d99842',
                  stock='e4ab65',bush='65321b',flange='a44721',bed='bc6835',cap='da9154',
                  deck='c6814f',belt='c5793f',walk='62463d',rail='ca873e',screen='98603d')
    path = OUT/'ieud.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.39,.32,-1],[0,26,0],82,None),
             ('interior',[.55,.38,-1],[0,23,0],10,None),
             ('section',[0,.02,-1],[0,27,0],83,(2,0)),
             ('joinery',[1,.52,-.6],[2.2,24.6,0],3.45,None)]

    def filters(i):
        x,y,z = tri.mean(1).T
        if i==1:
            return (abs(x)<5)&(y<26)&(y>19)&~np.isin(roles,["screen","leg","brace"])&~np.isin(roles,['ash','bark','post'])&((z>-2.7)|(y<20.3))
        if i==3:
            keep = (abs(x)<5)&(y>20)&np.isin(roles,['stock','bush','bed','cap','flange','stool'])
            tri[keep&(roles=='cap')] += [0,1,0]
            tri[keep&(roles=='flange')&(x>2.5)] += [.48,0,0]
            return keep
        return np.ones(len(tri),bool)
    compare('ieud',tri,rgb,views,filters)


if __name__=='__main__':
    main()
