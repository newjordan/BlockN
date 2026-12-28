"""python -m scripts.rinzoden_plates [--reload]"""
import sys
import numpy as np
from core.architecture import rinzoden
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(fork='b54720',spoke='eda851',jaw='943415',oakkey='ffcf23',
                  hashira='bf3314',gilt='ffbf40',drawer='a92816',label='ffe6ac',pull='ffaf17',
                  rail='e54a1e',fanrib='c56329',picket='bd3417',spindle='c2531c',
                  makito='d65a23',hijiki='a33617',masu='ffc15c',rim='f39421',relic='ffcc39')
    path = OUT/'rinzoden.glb'
    if '--reload' not in sys.argv:
        export(path,rinzoden.members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.32,.32,-1],[0,11,0],54,None),
             ('interior',[.27,.23,-1],[0,9,0],22,(2,-5.6)),
             ('section',[0,.03,-1],[0,13,0],46,(2,0)),
             ('joinery',[.75,.67,-1],[0,.35,-1.8],4.9,None)]

    def filters(i):
        x,y,z = tri.mean(1).T
        if i==1:
            return (y<18.3)&(roles!="ishi")&~np.isin(roles,['kawara','fanrib','plate'])
        if i==2:
            return z<14
        if i==3:
            keep = (abs(y-1.63)<.5)&np.isin(roles,['fork','spoke','jaw','oakkey'])
            keep &= (abs(tri[:,:,0])<=-.415*tri[:,:,2]).all(1)
            tri[:,:,1] -= 1.63
            tri[roles=='oakkey',:,1] += 1.4
            for role,axis,d in [('fork',1,.52),('jaw',0,.65)]:
                mask = roles==role
                tri[mask,:,axis] += d*np.sign(tri[mask,:,axis].mean(1))[:,None]
            return keep
        return np.ones(len(tri),bool)
    compare('rinzoden',tri,rgb,views,filters)


if __name__=='__main__':
    main()
