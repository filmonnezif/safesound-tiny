# meterd.py: keep ONE session open to the FNB58 for as long as the test lasts (the meter's USB data
# channel locks up if a session is closed and reopened). Writes cumulative counters to meter_now.json.
import json, os, time
from fnb58 import FNB58
m=FNB58()
while True:
    n,e,v,a=m.snap()
    with open('meter_now.tmp','w') as f: json.dump(dict(t=time.time(),n=n,e=e,v=v,a=a,reinits=m.reinits),f)
    os.replace('meter_now.tmp','meter_now.json'); time.sleep(0.5)
