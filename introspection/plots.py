"""Render print figures directly from bootstrap tables."""
from pathlib import Path
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker as mt
import numpy as np
import pandas as pd
navy='#122B46'; teal='#00786A'; orange='#BC4B24'; grey='#516579'; stone='#DCE4EB'; blue='#285DA8'
mpl.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.labelcolor':grey,'text.color':navy,'axes.titlecolor':navy,
 'axes.titleweight':'bold','axes.titlesize':12,'xtick.color':grey,'ytick.color':navy,'axes.spines.top':False,'axes.spines.left':False,'axes.spines.right':False,'axes.spines.bottom':False,'svg.fonttype':'none','svg.hashsalt':'relay'})
def tab(name,metric='hit',**criteria):
 d=pd.read_csv(f'estimates/{name}.csv')
 for k,v in criteria.items():d=d[d[k]==v]
 return d[d.metric==metric]
def draw(ax,row,y,color,marker='o',txt=None):
 v,l,h=row[['estimate','lo','hi']]*100
 ax.errorbar(v,y,xerr=[[v-l],[h-v]],fmt=marker,c=color,ms=7,mec='white',mew=.75,elinewidth=2.15,capsize=3,clip_on=False,zorder=5)
 if txt is not None:ax.text(txt,y,f'{v:.1f}%',va='center',ha='right',fontsize=10,weight='bold',color=color)
def axes(ax,names,lim,ticks,ref=25):
 ax.set_xlim(*lim);ax.set_ylim(len(names)-.5,-.5)
 ax.set_yticks(range(len(names)),names)
 ax.set_xticks(ticks);ax.xaxis.set_major_formatter(mt.PercentFormatter(100,decimals=0))
 ax.tick_params(axis='both',length=0,pad=7,labelsize=10)
 ax.grid(axis='x',color=stone,linewidth=.8)
 ax.axvline(ref,color=grey,ls=(0,(3,3)),lw=1.2)
def title(fig,headline,dek):
 fig.text(.035,.93,headline,fontsize=17,weight='bold',va='top')
 fig.text(.035,.84,dek,fontsize=10.5,color=grey,va='top')
def save(fig,name,note):
 fig.text(.035,.055,note,fontsize=9,color=grey)
 Path('figures').mkdir(exist_ok=True)
 for ext in ['png','svg']:
  fig.savefig(f'figures/{name}.{ext}',dpi=190,facecolor='white',metadata={'Date':None} if ext=='svg' else {})
 plt.close(fig)
def first():
 fig=plt.figure(figsize=(11.5,5))
 title(fig,'The same hidden edit supports different answers','First-token accuracy with four choices. Dashed lines mark chance. Each point averages over directions and fresh word lists.')
 for j,(name,model) in enumerate([('arms','Qwen3-4B  ·  192 blocks'),('scale','Qwen3-32B  ·  96 blocks')]):
  ax=fig.add_axes([.205+j*.411,.205,.319,.475])
  data=tab(name).set_index('arm')
  names=['Direct letter','Code in one step','Code after “?” in user text','Code after own report','Code after true letter']
  axes(ax,names if not j else ['']*5,[0,118],[0,25,50,75,100])
  ax.set_title(model,loc='left',pad=12)
  for i,(k,c) in enumerate(zip(['direct','lookup','blank','own','oracle'],[navy,orange,grey,teal,blue])):
   draw(ax,data.loc[k],i,c,txt=118)
 save(fig,'report','Intervals are 95% block bootstraps. Each checkpoint used its own selection procedure. The model’s report was inserted by the experimenter.')
def source():
 fig=plt.figure(figsize=(11.5,5.25))
 title(fig,'What changes the reported position?','Qwen3-4B  ·  192 blocks. Dots show means and bars show 95% paired-block bootstrap intervals.')
 ax=fig.add_axes([.185,.225,.295,.46])
 ax.set_title('A    Visible flag conflicts with edit',loc='left',pad=20)
 s=tab('source',metric='picks_flag',congruent=False).set_index('mode')
 axes(ax,['Ask for hidden letter','Ask for hidden code','Ask for visible letter','Ask for visible code'],[0,110],[0,25,50,75,100])
 for i,k in enumerate(['hiddenL','hiddenD','visibleL','visibleD']):draw(ax,s.loc[k],i,orange if i<2 else teal)
 ax.set_xlabel('Chose the visible flag',labelpad=12)
 ax=fig.add_axes([.635,.225,.323,.46])
 ax.set_title('B    Move two heads to the donor state',loc='left',pad=20)
 axes(ax,['Letter','Code'],[15,45],[15,20,25,30,35,40,45])
 for i,k in enumerate(['direct','lookup']):
  z=tab('patch','donor',mode=k).set_index('kind')
  for h,(cond,c) in enumerate([('intact',grey),('other',blue),('router',orange)]):
   draw(ax,z.loc[cond],i+(h-1)*.235,c,marker=['o','s','D'][h])
 ax.set_xlabel('Chose the donor position',labelpad=12)
 for x,lab,col in [(.636,'●  Intact',grey),(.72,'■  Control',blue),(.817,'◆  Heads 29, 31',orange)]:
  fig.text(x,.70,lab,color=col,fontsize=9)
 save(fig,'sources','A uses only disagreement trials. B uses the next position as donor at block 24 in format 0. Dashed lines mark uniform choice.')
if __name__=='__main__':first();source()
