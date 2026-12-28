"""python -m scripts.kanrantei_plates [--reload]"""
import sys
import numpy as np
from core.architecture.kanrantei import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(amber='ffae27',post='bd3014',paper='ffecc6',plate='bd4e22',hijiki='cd4821',
                  fork='a84c24',heel='fdad22',toe='ffe67a',spoke='e08349',plank='cc9259',bay='367b88',silk='ffdf91',finial='ffda35',rail='ed3715',pool='267587',
                  masu='fca93d',cliff='445552',altar='c8421b',renji='71382a',jewel='faba34',
                  foam='e4ffff',fall='78cedc')
    path = OUT/'kanrantei.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[-.39,.56,-1],[0,4,-7],94,None),
             ('interior',[-.52,.51,-1],[0,3,0],26,None),
             ('section',[-1,0,0],[0,8,-8],44,(0,-.1)),
             ('joinery',[-1,.64,-.7],[0,-1,-17],4,None)]

    def filters(i):
        x,y,z = tri.mean(1).T
        if i==1:
            return (abs(x)<9.2)&(z>=-7)&(y>=-.16)&(y<8.45)&(roles!='bay')
        if i==2:
            return (abs(x)<13)|(roles=='bay')
        if i==3:
            keep = (abs(x)<.6)&(abs(z+17)<1)&np.isin(roles,['fork','heel','toe'])
            tri[keep&(roles=='heel')] += [0,0,.89]
            tri[keep&(roles=='toe')] += [0,.15,-.89]
            return keep
        return np.ones(len(tri),bool)
    compare('kanrantei',tri,rgb,views,filters)


if __name__=='__main__':
    main()
