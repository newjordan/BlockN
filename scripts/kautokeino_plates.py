"""python -m scripts.kautokeino_plates [--reload]"""
import sys
import numpy as np
from core.architecture.kautokeino import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(snow='c6deeb',blade='c48643',drift='ff4421',tine='ffda88',
                  willow='a06239',bark='643829',blue='15346b',red='ba2623',gold='ffc739',
                  hide='f4d7ab',wall='934829',bench='d28844',walk='d7975e',spar='643722')
    name = 'kautokeino'
    path = OUT/f'{name}.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,r = reload(path)
    views = [('exterior',[.46,1,-1],[0,4,0],135,None),
             ('interior',[.38,.19,-1],[0,7,7],23,(2,-3)),
             ('section',[0,0,-1],[0,11,0],29,(2,-2.9)),
             ('joinery',[.67,.42,-1],[0,18,-.6],5.7,None)]
    x,y,z = tri.mean(1).T.copy()
    def filters(i):
        if i==3:
            keep = (abs(z)<3)&np.isin(r,['blade','drift'])
            tri[keep&(r=='drift'),:,2] -= 2.25
            tri[keep&(r=='blade')&(z<-.36),:,2] -= .72
            tri[keep&(r=='blade')&(z>.36),:,2] += .72
            return keep
        if i==2:
            return (abs(x)<15)&((z<3)|(r=='plate'))
        if i==1:
            return (abs(x)<15)&(z<24)&~((x>0)&np.isin(r,['blue','red','gold','hide','spar']))
        return np.ones(len(x),bool)
    compare(name,tri,rgb,views,filters)


if __name__=='__main__':
    main()
