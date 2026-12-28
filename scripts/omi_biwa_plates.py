"""python -m scripts.omi_biwa_plates [--reload]"""
import sys
import numpy as np
from core.architecture.omi_biwa import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(gold='ffc04a',red='ce321d',hashira='ac2417',paper='ffedc8',hull='492620',
                  shore='8b3821',leaf='dd9054',pin='f7c23b',collar='286e73',hijiki='da5923')
    path = OUT/'omi_biwa.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.39,.56,-1],[0,16,0],158,None),
             ('interior',[.54,.48,-1],[0,5,17],25,None),
             ('section',[1,0,0],[0,22,0],63,None),
             ('joinery',[.55,.66,-1],[17.8,1.32,-7.5],2.75,None)]
    x,y,z = tri.mean(1).T
    def filters(i):
        if i==1:
            return (abs(x)<13)&(z>10)&~np.isin(roles,["fascia","renji","paper","gold"])&(tri[:,:,1].max(1)<8.21)
        if i==2:
            return (x<.21)&(x>-10.5)
        if i==3:
            keep = (abs(x-17.8)<1)&(abs(z+7.5)<.6)&np.isin(roles,['shore','leaf','pin','collar'])
            tri[roles=='shore',:,2] -= .21
            tri[roles=='leaf',:,2] += .21
            for s in (-1,1):
                tri[(roles=='collar')&((z+7.5)*s>0),:,2] += .52*s
            return keep
        return np.ones(len(tri),bool)
    compare('omi_biwa',tri,rgb,views,filters)


if __name__=='__main__':
    main()
