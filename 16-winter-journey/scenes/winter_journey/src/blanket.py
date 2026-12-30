"""Read the same simulation as landing-take and change only its snow shader."""
import os,sys
os.environ['BLANKET']='1'
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from descent import *
