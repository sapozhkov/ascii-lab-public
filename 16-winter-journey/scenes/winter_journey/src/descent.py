import os,sys
os.environ.update(SURGE='1',PACKED='1',LANDING='1')
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import take as engine
from take import *
from landing import Powder
engine.sim=c.sim=m.sim=sim=Powder()
m.slices=sim.packet
def full_shot(i):
    raw=m.scene(i/24)
    im=c.frame(i/24,raw)
    if 312<=i<430:
        file,key=(('landing.py','def bind(') if i<339 else
                  ('mist.h','  float solid=') if i<371 else
                  ('landing.py','def intercept(') if i<390 else
                  ('landing.py','def ejecta('))
        if os.getenv('BLANKET')=='1' and 371<=i<403:
            file,key='blanket.h','C snowBase('
        im.paste(c.panel(file,key),(0,1296))
    return raw,im
