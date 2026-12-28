"""python -m scripts.kaidanin_plates [--reload]"""
import sys
import numpy as np
from core.architecture import kaidanin
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(drawkey='ffbe22',overlap='bf511d',underlap='f2a859',backing='914528',
                  hashira='b73517',gilt='ffbf40',lacquer='c73314',fringe='ffaf17',
                  cantring='ffb822',fanrib='c56329',throne='8b2414',dais='ddd3ba',
                  makito='d65a23',hijiki='a33617',masu='ffc15c',hanger='df8427',paper='fff3da')
    path = OUT/'kaidanin.glb'
    if '--reload' not in sys.argv:
        export(path,kaidanin.members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.32,.48,-1],[0,7,0],138,None),
             ('interior',[.27,.22,-1],[0,7,0],25,(2,-7.8)),
             ('section',[0,.03,-1],[0,13,0],46,(2,0)),
             ('joinery',[.45,.85,-1],[0,0,0],9,None)]

    def filters(i):
        x,y,z = tri.mean(1).T
        if i==1:
            return (abs(x)<11)&(z<11)&(y<15)&(roles!='kawara')&~np.isin(roles,['fanrib','packer','curb'])
        if i==2:
            return ((abs(x)<21)|(roles=='ishi'))&(tri[:,:,2].min(1)<20)
        if i==3:
            keep = (abs(tri[:,:,2]+9).max(1)<.5)&(abs(y-16)<1)&np.isin(roles,['drawkey','underlap','overlap','backing'])
            # Reject adjacent sectors sharing the same mitre plane, opposite winding.
            normal = np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0])
            keep &= (abs(x)<3.4)|(normal[:,0]*x>=0)
            tri[:,:,1] -= 16
            tri[:,:,2] += 9
            tri[roles=='drawkey',:,1] += 2.4
            tri[roles=='overlap',:,1] += .9
            tri[roles=='backing',:,2] -= 1.4
            return keep
        return np.ones(len(tri),bool)
    compare('kaidanin',tri,rgb,views,filters)


if __name__=='__main__':
    main()
