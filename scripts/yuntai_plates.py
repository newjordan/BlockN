"""python -m scripts.yuntai_plates [--reload]"""
import sys
import numpy as np
from core.architecture import chinese, yuntai
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for role,kind in chinese.KINDS.items():
        COLORS[role] = bytes(chinese.PALETTE.get(role,chinese.PALETTE.get(kind,chinese.MARBLE))[:3]).hex()
    COLORS.update(marble='dfd7c7',paving='cfcabc',well='218084',leaf='ffd24f',mirror='194268',
                  pearl='ffe696',lip='bf3222',trimmer='ba3823',pendentive='ef9621',gong='bc3921',
                  qiao='348687',shengdou='ffc253',sandou='ffbb54',ludou='b95125',inner_column='aa281d')
    COLORS.update(socket='178e8d',cantilever='bf4322',transom='ffa733',earcup='1c7478',
                  outrigger='d65e22',leg='a62b16',sway='cb682c',hide='ffdfa6',lace='ffae42',
                  rim='cd3616',shell='782719',column='c03219',kawara='e49a22',newel='ece4d1')
    path = OUT/'yuntai.glb'
    if '--reload' not in sys.argv:
        export(path,yuntai.members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.32,.53,-1],[0,18,-9],126,None),
             ('interior',[.42,.23,-1],[33,15,-35],27,(2,-38)),
             ('section',[-1,0,0],[0,21,-10],90,(0,-.1)),
             ('joinery',[-.08,.68,-1],[43.26,17.53,-38.76],3.1,None)]

    def filters(i):
        x,y,z = tri.mean(1).T
        if i==2:
            return (z>-30)|(x<12)
        if i==3:
            keep = (x>41)&(z<-37)&np.isin(roles,['socket','cantilever','transom','earcup','outrigger'])
            for role,center,shift in [('socket',.06,0),('cantilever',.24,0),
                                      ('transom',.24,.18),('earcup',.42,.18),('outrigger',.54,.18)]:
                mask = keep & (roles==role)
                tier = np.rint((y[mask,None]-16.6-center)/.36)
                tri[mask,:,1] += .36*tier+shift
            return keep
        if i==1:
            return (x>20)&(z<-30)&(y>10)&(y<20)
        return np.ones(len(tri),bool)
    compare('yuntai',tri,rgb,views,filters)


if __name__=='__main__':
    main()
