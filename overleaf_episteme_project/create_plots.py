from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
out=Path(r'C:\Users\pavip\OneDrive\Desktop\EPISTEME\overleaf_episteme_project\figures'); out.mkdir(parents=True,exist_ok=True)
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.titlesize':12,'axes.labelsize':10,'legend.fontsize':8.5,'figure.facecolor':'white','axes.facecolor':'white','savefig.facecolor':'white'})
colors={'A':'#8E9AA6','B':'#6B9AC4','C':'#55A69B','D':'#1B568A','NoDedup':'#E2A24F'}
labels={'A':'Single-shot','B':'Persistent memory','C':'Evidence counting','D':'EPISTEME'}
def clean(ax):
 ax.spines[['top','right']].set_visible(False); ax.grid(axis='y',color='#DCE3E8',linewidth=.7); ax.set_axisbelow(True)
# Experiment 1 trajectory with saved 95% CI margins
means={'A':[74.38,75.62,75.62],'B':[79.38,79.38,80.62],'C':[75.62,81.88,81.88],'D':[81.25,75.00,75.00]}
errs={'A':[12.45,12.90,12.90],'B':[11.75,11.75,12.07],'C':[16.16,12.34,12.34],'D':[12.13,12.61,12.61]}
fig,ax=plt.subplots(figsize=(7.8,3.35),constrained_layout=True)
for k in ['A','B','C','D']:
 ax.errorbar([1,2,3],means[k],yerr=errs[k],color=colors[k],marker='o',lw=2,ms=5,capsize=3,label=labels[k])
ax.set(xlim=(.85,3.15),ylim=(40,102),xticks=[1,2,3],xlabel='Interaction (same evidence E1 repeated)',ylabel='Mean confidence (%)')
clean(ax); ax.legend(ncol=2,loc='lower center',bbox_to_anchor=(.5,1.02),frameon=False)
fig.savefig(out/'exp1_trajectory.png',dpi=220);plt.close(fig)
# Experiment 2 EIS
vals=[-10.83,-2.50,0.00,-2.50]; margins=[12.84,10.18,0,14.62]
fig,ax=plt.subplots(figsize=(7.2,3.2),constrained_layout=True)
y=np.arange(4)
ax.barh(y,vals,color=[colors[k] for k in ['A','B','C','D']],height=.58)
for i,(v,e) in enumerate(zip(vals,margins)):
 ax.errorbar(v,i,xerr=e,fmt='none',ecolor='#263746',capsize=3,lw=1.2)
 ax.text(v+(0.6 if v>=0 else -0.6),i,f'{v:+.2f}',ha='left' if v>=0 else 'right',va='center',fontsize=9,fontweight='bold')
ax.axvline(0,color='#25394A',lw=1)
ax.set(yticks=y,yticklabels=[labels[k] for k in ['A','B','C','D']],xlim=(-27,17),xlabel='EIS (confidence percentage points)',title='Experiment 2 | n = 12 claims')
ax.invert_yaxis(); clean(ax);ax.grid(axis='x',color='#DCE3E8');ax.grid(axis='y',visible=False)
fig.savefig(out/'exp2_eis.png',dpi=220);plt.close(fig)
# Experiment 3 order agreement
vals=[0,25,12.5,37.5]
fig,ax=plt.subplots(figsize=(6.6,3.1),constrained_layout=True)
bars=ax.bar([labels[k] for k in ['A','B','C','D']],vals,color=[colors[k] for k in ['A','B','C','D']],width=.62)
for b,v in zip(bars,vals): ax.text(b.get_x()+b.get_width()/2,v+1.5,f'{v:.1f}%',ha='center',va='bottom',fontsize=9,fontweight='bold')
ax.set(ylim=(0,48),ylabel='Forward/reverse final-label agreement (%)',title='Experiment 3 | n = 8 claims')
clean(ax);ax.grid(axis='x',visible=False)
fig.savefig(out/'exp3_order.png',dpi=220);plt.close(fig)
# Experiment 4 shift outcomes
res=np.array([62.5,62.5,62.5,62.5]); acc=np.array([62.5,62.5,62.5,50.0]); x=np.arange(4);w=.34
fig,ax=plt.subplots(figsize=(7.2,3.15),constrained_layout=True)
b1=ax.bar(x-w/2,res,w,label='Resolved',color='#8FB7D8');b2=ax.bar(x+w/2,acc,w,label='Post-shift accuracy',color=[colors[k] for k in ['A','B','C','D']])
for bars in [b1,b2]:
 for b in bars: ax.text(b.get_x()+b.get_width()/2,b.get_height()+1,f'{b.get_height():.1f}',ha='center',va='bottom',fontsize=8)
ax.set(xticks=x,xticklabels=['Single-shot','Memory','Counting','EPISTEME'],ylim=(0,79),ylabel='Claims (%)',title='Experiment 4 | n = 8 claims')
clean(ax);ax.grid(axis='x',visible=False);ax.legend(frameon=False,ncol=2,loc='upper center',bbox_to_anchor=(.5,1.02))
fig.savefig(out/'exp4_shift.png',dpi=220);plt.close(fig)
# Experiment 5 ablation trajectory
fig,ax=plt.subplots(figsize=(6.4,3.05),constrained_layout=True)
ax.errorbar([1,2,3],[68.75,62.50,62.50],yerr=[21.63,19.35,19.35],color=colors['D'],marker='o',lw=2,ms=5,capsize=3,label='Full EPISTEME')
ax.errorbar([1,2,3],[62.50,66.25,62.50],yerr=[19.35,19.45,19.35],color=colors['NoDedup'],marker='o',lw=2,ms=5,capsize=3,label='No deduplication')
ax.set(xlim=(.85,3.15),ylim=(35,95),xticks=[1,2,3],xlabel='Interaction',ylabel='Mean confidence (%)',title='Deduplication ablation | n = 8 claims')
clean(ax);ax.legend(frameon=False,ncol=2,loc='lower center',bbox_to_anchor=(.5,1.02))
fig.savefig(out/'exp5_ablation.png',dpi=220);plt.close(fig)
# Selective metrics overview
coverage=[56.25,68.75,66.67,60.42]; selective=[100,90.91,90.62,100]
fig,ax=plt.subplots(figsize=(6.4,3.05),constrained_layout=True)
x=np.arange(4);w=.34
b1=ax.bar(x-w/2,coverage,w,label='Coverage',color='#8FB7D8');b2=ax.bar(x+w/2,selective,w,label='Selective accuracy',color=[colors[k] for k in ['A','B','C','D']])
for bars in [b1,b2]:
 for b in bars: ax.text(b.get_x()+b.get_width()/2,b.get_height()+1,f'{b.get_height():.1f}',ha='center',fontsize=7.5)
ax.set(xticks=x,xticklabels=['Single-shot','Memory','Counting','EPISTEME'],ylim=(0,118),ylabel='Percent',title='Experiment 1 | committed prediction view')
clean(ax);ax.grid(axis='x',visible=False);ax.legend(frameon=False,ncol=2,loc='upper center',bbox_to_anchor=(.5,1.02))
fig.savefig(out/'selective_metrics.png',dpi=220);plt.close(fig)
print('WROTE',len(list(out.glob('*.png'))),'plots',out)
