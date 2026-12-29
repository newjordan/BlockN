"""python -m scripts.kanazawa_matsu_plates [--reload]"""
import sys
import numpy as np
from core.architecture.kanazawa_matsu import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(hashira='964420',keta='e48836',hari='fac675',highpin='38cfbe',lowpin='cb2526',
                  stay='ffc86b',snow='edfaff',lake='357587',bank='476757',needles='195a48',
                  gold='f3b552',red='c52e21',paper='ffeabe',tatami='c3b66c',coffer='592b20')
    name = 'kanazawa_matsu'
    path = OUT/f'{name}.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,r = reload(path)
    views = [('exterior',[.36,.6,-1],[0,6,-16],106,None),
             ('interior',[.58,.49,-1],[0,4,0],18,(2,-3)),
             ('section',[-1,0,0],[0,7,-18],68,(0,0)),
             ('joinery',[.73,.71,-1],[0,7.68,0],6.2,None)]
    x,y,z = tri.mean(1).T.copy()
    def filters(i):
        if i==1:
            return (abs(x)<12)&(tri[:,:,1].max(1)<7.73)&(y>1)&(z<9)&(z>-9)&((z>3)|(y<7.01)|np.isin(r,["keta","hari","hashira","lowpin","highpin"]))
        if i==2:
            return (x<4)&(x>-4)&~np.isin(r,["needles","snow","stay","branch"]) | ((r=="snow")&(abs(x)<4)&(z>-13))
        if i==3:
            keep = (abs(x)<2)&(abs(z)<2)&np.isin(r,['hashira','keta','hari','highpin','lowpin'])
            tri[r=='keta',:,1] += .87
            tri[r=='hari',:,1] += 1.75
            tri[r=='highpin',:,2] -= 1.45
            tri[r=='lowpin',:,0] += 1.45
            return keep
        return np.ones(len(x),bool)
    compare(name,tri,rgb,views,filters)


if __name__=='__main__':
    main()
