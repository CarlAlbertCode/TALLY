"""Recreate Figure 3 from the saved endpoint predictions."""
import csv
import os
from pathlib import Path

import numpy as np

os.environ['SOURCE_DATE_EPOCH'] = '1797120000'
root = Path(__file__).resolve().parent
with (root / 'history.csv').open(newline='', encoding='utf8') as f:
    rows = list(csv.DictReader(f))
mod = list(dict.fromkeys(r['model'] for r in rows))
arms = ['noappend', 'identity80', 'identity_then_identity', 'identity_then_uniform']
counts = np.array([[sum(r['expected'] != r[a] for r in rows if r['model'] == m)
                    for a in arms] for m in mod])

import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
mpl.rcParams.update({'font.family':'DejaVu Sans','pdf.fonttype':42,'font.size':8.8,'axes.linewidth':0.6})
fig,ax=plt.subplots(figsize=(6,1.97))
ax.set(xlim=(0,6),ylim=(0,1.97));ax.axis('off');fig.subplots_adjust(left=0,right=1,top=1,bottom=0)
ink='#152939';light='#d6e2eb';colors=['#486782','#476581','#b04d25','#00776f']
for i,model in enumerate(mod):
 y=1.14-.268*i
 ax.text(.017,y,'$'+model[0].upper()+'_5$  '+model[3:],ha='left',va='center',color=ink,fontsize=9)
for j,name in enumerate(['Original','80 identities','80 identities','Neutral word']):
 x=1.04+j*1.255
 ax.text(x+.525,1.479,name,ha='center',color=colors[j],va='center',weight='bold',fontsize=8.1)
 for i in range(4):
  y=1.14-.268*i;n=counts[i,j]
  ax.plot([x,x+.71],[y,y],c='#e3e9ed',lw=5.5,solid_capstyle='butt',zorder=0)
  if n:ax.plot([x,x+.71*n/400],[y,y],c=colors[j],lw=5.5,solid_capstyle='butt')
  else:ax.plot([x],[y],'o',ms=3.4,c=colors[j])
  ax.text(x+1.033,y,str(n),ha='right',va='center',color=ink,fontsize=8.75)
ax.text(.017,1.48,'Model',color=ink,va='center',weight='bold',fontsize=8.1)
for x,y,t in [(.02,2.06,'Prefix'),(2.18,3.4,'First extension'),(3.49,5.91,'Choice of second extension')]:
 ax.plot([x,y],[1.645,1.645],color='#718491',lw=.58)
 ax.text((x+y)*.5,1.797,t,color=ink,va='center',ha='center',fontsize=8.4)
for x in [2.18,3.46]:ax.plot([x,x],[.21,1.56],color=light,lw=.68)
ax.text(.02,.043,'Wrong endpoint predictions out of 704 per model. All bars use the same scale (0 to 400).',color='#344c5f',fontsize=7.9)
fig.savefig(root/'history.pdf',metadata={'Title':'Errors after words that preserve the task state','Creator':'Matplotlib','Author':'Carlo Alberto Cacopardo'})
plt.close(fig)
