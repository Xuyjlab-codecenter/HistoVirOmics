import pandas as pd, numpy as np, json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import gridspec
from matplotlib.patches import Patch
from scipy.stats import mannwhitneyu, kruskal

plt.rcParams.update({
    'font.family':'Liberation Sans','font.size':6.5,
    'axes.linewidth':0.6,'xtick.major.width':0.5,'ytick.major.width':0.5,
    'xtick.major.size':2.5,'ytick.major.size':2.5,'pdf.fonttype':42,'ps.fonttype':42,
    'axes.spines.top':False,'axes.spines.right':False,'savefig.dpi':600,
})
BLUE='#0072B2'; ORANGE='#D55E00'; SKY='#56B4E9'; GREEN='#009E73'; GREY='#999999'

# data
sc=pd.read_csv('/path/to/histoviriomics/analysis/R2.5_validation/stats/input_200.csv')
bcr=pd.read_csv('/tmp/agent_clinprobe/brca_patient_clean.csv',dtype=str,usecols=['bcr_patient_barcode','er_status_by_ihc'])
d=sc.merge(bcr,left_on='case_submitter_id',right_on='bcr_patient_barcode',how='left')
d['ER']=d.er_status_by_ihc.map({'Positive':'ER+','Negative':'ER−'})
e=d.dropna(subset=['ER','S2']).copy()
pca=pd.DataFrame(json.load(open('/tmp/agent_clinprobe/cbio_SUBTYPE_PATIENT.json')))
pca=pca.rename(columns={'patientId':'case_submitter_id','value':'SUBTYPE'})[['case_submitter_id','SUBTYPE']]
d2=sc.merge(pca,on='case_submitter_id',how='left').dropna(subset=['SUBTYPE','S2'])
d2['SUB']=d2.SUBTYPE.str.replace('BRCA_','',regex=False)
icc=pd.read_csv('/tmp/agent_probe/pathway_icc.csv').dropna(subset=['ICC'])
t=pd.read_csv('/tmp/agent_probe/task1_results.csv').set_index('score')
prot=pd.read_csv('/tmp/agent_probe/protein_channel_icc.csv').dropna(subset=['ICC'])

fig=plt.figure(figsize=(7.1,5.0))  # 180 x 127 mm
gs=gridspec.GridSpec(2,2,width_ratios=[1,1.25],height_ratios=[1,1.05],wspace=0.34,hspace=0.42,
                     left=0.075,right=0.985,top=0.94,bottom=0.10)

def boxpanel(ax,groups,labels,colors,ylabel,title,pairs):
    data=[groups[g] for g in labels]
    bp=ax.boxplot(data,widths=0.55,patch_artist=True,showfliers=False,
                  medianprops=dict(color='black',lw=0.9),
                  boxprops=dict(lw=0.6),whiskerprops=dict(lw=0.6),capprops=dict(lw=0.6))
    for patch,c in zip(bp['boxes'],colors): patch.set_facecolor(c); patch.set_alpha(0.55); patch.set_edgecolor('black')
    rng=np.random.default_rng(7)
    for i,g in enumerate(labels):
        y=groups[g]; x=i+1+rng.uniform(-0.13,0.13,len(y))
        ax.scatter(x,y,s=2.2,color=colors[i],alpha=0.55,linewidths=0,rasterized=True)
    ax.set_xticks(range(1,len(labels)+1)); ax.set_xticklabels(labels,fontsize=6.5)
    ax.set_ylabel(ylabel,fontsize=6.8); ax.set_title(title,fontsize=7.2,pad=3)
    # significance bracket
    ymax=max(np.max(v) for v in data); ymin=min(np.min(v) for v in data)
    step=(ymax-ymin)*0.10; y=ymax+step*0.8
    for (a,b,txt) in pairs:
        ax.plot([a,a,b,b],[y,y+step*0.35,y+step*0.35,y],lw=0.55,color='black')
        ax.text((a+b)/2,y+step*0.45,txt,ha='center',va='bottom',fontsize=5.8)
        y+=step*1.15
    ax.set_ylim(ymin-step*0.2,y)
    return ax

ax=fig.add_subplot(gs[0,0])
boxpanel(ax,{'ER+':e.loc[e.ER=='ER+','S2'].values,'ER−':e.loc[e.ER=='ER−','S2'].values},['ER+','ER−'],
         [BLUE,ORANGE],'S2 virtual Ki67','a  ER status (n = 185)',[(1,2,'P = 0.0014')])
ax.text(0.03,0.84,'permutation P = 0.0009',transform=ax.transAxes,fontsize=5.6,va='top',color='#444444')

ax=fig.add_subplot(gs[0,1])
sub_order=['LumA','LumB','Basal','Her2','Normal']
cols=[BLUE,SKY,ORANGE,GREEN,GREY]
groups={g:d2.loc[d2.SUB==g,'S2'].dropna().values for g in sub_order}
labels=[f'{g}\n(n={len(groups[g])})' for g in sub_order]
boxpanel(ax,{lab:groups[g] for lab,g in zip(labels,sub_order)},labels,cols,'S2 virtual Ki67','b  PAM50 subtype (n = 176)',[])
# basal vs LumA bracket
y=0.0086
ax.plot([1,1,3,3],[y,y+0.00025,y+0.00025,y],lw=0.55,color='black')
ax.text(2,y+0.00032,r'$P = 1.3 \times 10^{-5}$',ha='center',va='bottom',fontsize=5.8)
ax.text(0.03,0.96,r'Kruskal–Wallis $P = 7.5 \times 10^{-5}$',transform=ax.transAxes,fontsize=5.6,va='top',color='#444444')

ax=fig.add_subplot(gs[1,0])
ax.hist(icc.ICC,bins=np.arange(0.2,0.92,0.04),color=SKY,edgecolor='white',linewidth=0.4)
ax.axvline(icc.ICC.median(),color=ORANGE,lw=1.0)
ax.text(icc.ICC.median()+0.012,ax.get_ylim()[1]*0.92,f'median = {icc.ICC.median():.2f}\nIQR {icc.ICC.quantile(.25):.2f}–{icc.ICC.quantile(.75):.2f}',
        fontsize=5.8,va='top')
ax.set_xlabel('Within-tumour ICC of KEGG pathway score',fontsize=6.8)
ax.set_ylabel('Number of pathways',fontsize=6.8)
ax.set_title('c  Cross-slide pathway reproducibility (83 pathways)',fontsize=7.2,pad=3,loc='left')
ax.text(0.03,0.07,'374 tumours / 767 slides; permutation P = 0.005',transform=ax.transAxes,fontsize=5.6,va='bottom',color='#444444')

ax=fig.add_subplot(gs[1,1])
scores=['S1','S0','S2']
x=np.arange(len(scores)); w=0.36
icc_vals=[t.loc[s,'ICC'] for s in scores]; rho_vals=[t.loc[s,'replicate_spearman'] for s in scores]
b1=ax.bar(x-w/2,icc_vals,w,color=BLUE,label='ICC(1,1)',linewidth=0)
b2=ax.bar(x+w/2,rho_vals,w,color=SKY,label='Replicate Spearman ρ',linewidth=0)
for bars in (b1,b2):
    for r in bars:
        ax.text(r.get_x()+r.get_width()/2,r.get_height()+0.02,f'{r.get_height():.2f}',ha='center',fontsize=5.4)
ax.axhline(prot.ICC.median(),color=GREY,ls='--',lw=0.6,label=f'Protein panel median ICC {prot.ICC.median():.2f}')
ax.set_xticks(x); ax.set_xticklabels(['S1\nmetabolism','S0\nG2-M','S2\nvirtual Ki67'])
ax.set_ylim(0,0.9); ax.set_ylabel('Reproducibility',fontsize=6.8)
ax.set_title('d  Score-level cross-slide reproducibility',fontsize=7.2,pad=3,loc='left')
ax.legend(frameon=False,fontsize=5.6,loc='upper right')

fig.savefig('/path/to/histoviriomics/analysis/Validation_Figures/figures/Supplementary_FigS11_reproducibility_construct.pdf')
fig.savefig('/path/to/histoviriomics/analysis/Validation_Figures/figures/Supplementary_FigS11_reproducibility_construct.png',dpi=600)
print('saved')
