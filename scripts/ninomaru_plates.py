"""python -m scripts.ninomaru_plates [--reload]"""
import sys
import numpy as np
from core.architecture import ninomaru
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(peg='ffd14d',batten='b74223',stringer='cd914f',back='36485b',
                  tongue='66869b',nail='292744',copper='336966',gilt='edb448',
                  leaf='e8bf67',pine='255542',needle='458256',tatami='dac883',
                  heri='2d4541',rail='ac3314',plank='da9e56',gold='efba42',paper='fff2d5')
    path = OUT/'ninomaru.glb'
    if '--reload' not in sys.argv:
        export(path,ninomaru.members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[1,1.1,-.72],[0,5,49],134,None),
             ('interior',[.54,.74,-1],[7,1,32],31,None),
             ('section',[-1,0,0],[0,5,23],39,(0,0)),
             ('joinery',[-1,.65,-1],[1.48,.64,16.125],.85,None)]

    def filters(i):
        if i==1:
            return (tri[:,:,1].max(1)<5.4) & (tri[:,:,2].min(1)>18) & ~np.isin(roles,["copper","rib","gilt"])
        if i==3:
            keep = np.isin(roles,['stringer','batten','peg','back','tongue','nail']) & (abs(tri[:,:,2].mean(1)-16.125)<.125) & (tri[:,:,0].min(1)>0)
            tri[roles=='peg',:,0] += .24
            tri[roles=='nail',:,1] += .1
            return keep
        return np.ones(len(tri),bool)
    compare('ninomaru',tri,rgb,views,filters)


if __name__=='__main__':
    main()
