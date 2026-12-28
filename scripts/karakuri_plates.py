"""python -m scripts.karakuri_plates [--reload]"""
import sys
import numpy as np
from core.architecture import karakuri
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(pile='a42914',hashira='bb3321',robe='b91c12',obi='ffb821',sleeve='ef512a',
                  fan='ffcd32',hat='262033',mask='fff3cb',eye='190e0b',screen='245060',
                  cam='e06f22',drawkey='ffc520',sole='bc3013',pushrod='efa662',roller='30a785',
                  girt='852915',shaft='483021',clevis='a14820',bearing='c88745',guide='268379')
    path = OUT/'karakuri.glb'
    if '--reload' not in sys.argv:
        export(path,karakuri.members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.36,.45,-1],[0,14,0],99,None),
             ('interior',[.43,.21,-1],[0,9.7,0],14,(2,-2)),
             ('section',[0,.04,-1],[0,10,0],46,(2,-.6)),
             ('joinery',[.8,.48,-1],[1.55,7.92,0],2.93,None)]

    def filters(i):
        x,y,z = tri.mean(1).T
        if i==1:
            return (abs(x)<9)&(y<13.7)&~np.isin(roles,["taruki","kawara","fascia"])
        if i==2:
            return abs(x)<23
        if i==3:
            keep = ((x>0)&(x<3)|(roles=="shaft"))&np.isin(roles,['cam','sole','clevis','drawkey','pushrod','shaft'])
            tri[roles=='drawkey',:,2] -= .66
            tri[roles=='clevis',:,2] += .21*np.sign(z[roles=='clevis',None])
            return keep
        return np.ones(len(tri),bool)
    compare('karakuri',tri,rgb,views,filters)


if __name__=='__main__':
    main()
