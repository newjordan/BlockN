"""python -m scripts.chiloe_arco_plates [--reload]"""
import sys
import numpy as np
from core.architecture.chiloe_arco import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(blue='246087',sea='348a95',jade='417d78',verdigris='519d92',
                  copper='618b80',cream='ffefc1',water='235373',glass='ffb95c',
                  gold='eda646',inner='db803f',outer='984325',drift='28cbbc',
                  mast='914221',chord='cd7641',runner='be3530',wharf='ae805a',
                  seat='eba364',sling='e2a157',lining='eeb873',knee='c26331')
    name = 'chiloe_arco'
    path = OUT/f'{name}.glb'
    if '--reload' not in sys.argv:
        export(path,members,emission={'glass':[1,.45,.08]})
    tri,rgb,r = reload(path)
    x,y,z = (tri.min(1)+tri.max(1)).T/2
    views = [('exterior',[.42,.66,-1],[0,15,9],108,None),
             ('interior',[.72,.54,-1],[0,9,28],35,None),
             ('section',[1,0,0],[0,8,28],34,None),
             ('joinery',[1,.57,.62],[0,18.6,28],4.7,None)]

    def filters(i):
        if i==3:
            mask = np.isin(r,['inner','outer','drift'])&(abs(x)<.75)&(z>14)
            tri[r=='inner',:,1] -= .68
            tri[r=='outer',:,1] += .68
            tri[r=='drift',:,0] += 1.0
            return mask
        if i==2:
            return (x<.5)&(x>-3.8)&(z>10)&(r!='water')
        if i==1:
            angle = np.arctan2(x,z)
            skin = np.isin(r,['gold','blue','sea','cream','glass','jade','copper','verdigris','lining'])
            frame = np.isin(r,['inner','outer','mast','knee','chord','capital','pile','sling','drift'])
            return (angle>-.62)&(angle<.32)&(r!='water')&(~skin|((np.hypot(x,z)>39.7)&(y<10.8)))&(frame|((angle>-.59)&(angle<.295)))
        return np.ones(len(x),bool)
    compare(name,tri,rgb,views,filters)


if __name__=='__main__':
    main()
