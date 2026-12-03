"""Publication figures/tables from the frozen 200-test archives; no simulations.

Run from the repository root: python code/scripts/make_fedbo_200_figures.py
Use 'check', 'status' or 'collect' to audit inputs, verify exports or stage them.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import xml.etree.ElementTree as ET

for _name in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS'):
    os.environ[_name] = '1'

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
LOCK = REPO / 'docs/protocol/fedbo_200_freeze.json'
BO = REPO / 'code/results/tracking_budget_200_v1'
ROAD = REPO / 'code/results/tracking_continuous_200_v1'
FIG = REPO / 'latex/figures/fedbo200'
GEN = REPO / 'latex/generated/fedbo200'
METHODS = dict(A='peer_gp_bo', B='peer_local_cost_bo', D='peer_exact_shared_bo', E='peer_exact_local_bo')
COLORS = dict(A='#657790', B='#ad7a2c', D='#007d75', E='#8262a5')
EXPECTED = ['overview', 'success', 'failed_requests', 'deployment_cost', 'deployment_tracking',
            'deployment_rate', 'budget_tradeoff', 'context_frequency', 'trace_bends', 'trace_lane_changes']


def sha(path, normalize=False):
    value = path.read_bytes()
    return hashlib.sha256(value.replace(b'\r\n', b'\n') if normalize else value).hexdigest()


def check():
    cfg = json.loads(LOCK.read_text(encoding='utf-8'))
    if cfg['budget_per_client'] != 200 or cfg['beta_bo'] != .5 or cfg['methods'] != list(METHODS):
        raise RuntimeError('The frozen paper protocol differs.')
    for name, spec in cfg['locked_files'].items():
        path = REPO / name
        if not path.exists() or sha(path, spec['normalize_crlf']) != spec['sha256']:
            raise RuntimeError('Missing or changed frozen source: ' + name)
    for root, signature in [(BO, cfg['budget_signature']), (ROAD, cfg['driving_signature'])]:
        if json.loads((root / 'completion.json').read_text())['signature'] != signature:
            raise RuntimeError('A source study is not complete.')
    print(f'Frozen inputs verified: {len(cfg["locked_files"])} files. No BO, GP refits or rollouts.', flush=True)
    return cfg


def save(fig, name):
    import matplotlib.pyplot as plt
    fig.savefig(FIG / (name + '.pdf'), bbox_inches='tight', facecolor='white',
                metadata={'CreationDate': None, 'ModDate': None})
    plt.close(fig)


def overview():
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
    fig, ax = plt.subplots(figsize=(6.55, 2.45))
    ax.set(xlim=(0, 6.6), ylim=(0, 2.7)); ax.axis('off')
    nodes = [('test', .05, 1.72, 'Paid vehicle test\n(gains, context) -> cost + eligibility'),
             ('bo', 2.30, 1.72, 'Local cost posterior + query rule\npeer verification, otherwise BO'),
             ('fleet', 4.55, 1.72, 'Fleet exchange\npeer gains: all; cost records: D'),
             ('gains', .05, .25, 'Locally tested gain catalogue\nbest eligible paid gain per context'),
             ('schedule', 2.30, .25, 'Prescribed gain scheduler\nreference context + interpolation'),
             ('drive', 4.55, .25, 'Continuous driving\nfixed gains catalogue; no learning')]
    for key, x, y, label in nodes:
        ax.add_patch(FancyBboxPatch((x, y), 2., .55, boxstyle='round,pad=0.025',
                                   facecolor='#edf6f4' if key in ['bo','gains'] else '#f4f5f6',
                                   edgecolor=COLORS['D'] if key in ['bo','gains'] else '#58636a', lw=.9))
        ax.text(x + 1., y + .275, label, ha='center', va='center', fontsize=7)
    def arrow(a, b, text='', offset=(0,0), curve=0):
        ax.add_patch(FancyArrowPatch(a, b, arrowstyle='-|>', mutation_scale=9, lw=.9,
                                    color='#4c575c', connectionstyle=f'arc3,rad={curve}'))
        if text:
            ax.text((a[0]+b[0])/2+offset[0], (a[1]+b[1])/2+offset[1], text,
                    fontsize=6.7, ha='center', va='center', bbox=dict(facecolor='white', edgecolor='none', pad=.5))
    arrow((2.30,2.13),(2.05,2.13),curve=.65)
    arrow((2.05,1.85),(2.30,1.85),curve=.65)
    ax.text(2.17,2.40,'query / observation',ha='center',fontsize=6.7)
    arrow((4.55,2.04),(4.30,2.04))
    arrow((4.30,1.85),(4.55,1.85))
    ax.text(4.42,2.40,'delivered prior-round messages',ha='center',fontsize=6.7)
    arrow((1.05,1.70),(1.05,.83),'paid incumbent',(.48,0))
    arrow((2.05,.52),(2.30,.52))
    arrow((4.30,.52),(4.55,.52))
    ax.axhline(1.13,color='#b5bdc0',ls='--',lw=.8)
    ax.text(.05,2.58,'Tuning: at most 200 charged tests per client',fontsize=8,fontweight='bold')
    ax.text(3.70,.99,'Deployment: the communication and learning loop is stopped',fontsize=7.5,ha='center')
    save(fig,'overview')
    # Editable overview with exactly the same six roles and connections.
    graph=ET.Element('mxGraphModel',dx='1100',dy='600',grid='1',page='1',pageWidth='1100',pageHeight='600')
    root=ET.SubElement(graph,'root'); ET.SubElement(root,'mxCell',id='0');ET.SubElement(root,'mxCell',id='1',parent='0')
    for key,x,y,label in nodes:
        c=ET.SubElement(root,'mxCell',id=key,value=label,vertex='1',parent='1',style='rounded=1;whiteSpace=wrap;html=0;fillColor=#edf6f4;strokeColor=#007d75;fontSize=14;')
        ET.SubElement(c,'mxGeometry',x=str(35+150*x),y=str(50+140*(2.3-y)),width='300',height='85',attrib={'as':'geometry'})
    for i,(a,b,label) in enumerate([('bo','test','charged query'),('test','bo','local observation'),('bo','fleet','publish'),('fleet','bo','delivered messages'),('test','gains','paid incumbent'),('gains','schedule','frozen catalogue'),('schedule','drive','filtered gains')]):
        c=ET.SubElement(root,'mxCell',id='edge'+str(i),value=label,edge='1',parent='1',source=a,target=b,style='edgeStyle=orthogonalEdgeStyle;endArrow=block;html=0;')
        ET.SubElement(c,'mxGeometry',relative='1',attrib={'as':'geometry'})
    (FIG/'overview.drawio').write_text(ET.tostring(graph,encoding='unicode')+'\n',encoding='utf-8')


def tuning_figures():
    import matplotlib.pyplot as plt
    trials = pd.read_csv(BO/'client_outcomes.csv').query("scope == 'fixed_24_contexts' and queries >= 24")
    rng=np.random.default_rng(27413); draws=rng.integers(10,size=(20000,10))
    fig, ax = plt.subplots(figsize=(3.15,2.35))
    for letter, method in METHODS.items():
        data=trials[trials.method==method].groupby(['queries','seed']).context_success.mean().unstack('seed')*100
        values=data.to_numpy(); means=values.mean(axis=1)
        bounds=np.quantile(values[:,draws].mean(axis=2),[.025,.975],axis=1)
        ax.plot(data.index,means,label=letter,color=COLORS[letter],marker='o',ms=2.7,lw=1.3)
        ax.fill_between(data.index,bounds[0],bounds[1],color=COLORS[letter],alpha=.10,lw=0)
    ax.set(xlabel='Paid tests per client',ylabel='Near-reference contexts [%]',xlim=(20,204),ylim=(0,100),xticks=[24,50,100,150,200])
    ax.legend(ncol=4,loc='lower right',handlelength=1.,columnspacing=.7)
    ax.grid(alpha=.15); save(fig,'success')
    failure=pd.read_csv(REPO/'docs/analysis/budget_200/failure_windows.csv')
    fig,ax=plt.subplots(figsize=(3.15,2.35)); x=np.arange(4)
    for j,budget in enumerate([100,200]):
        values=[failure[(failure.method==m)&(failure.after_tests==0)&(failure.through_tests==budget)].failed_request_percent.iloc[0] for m in METHODS.values()]
        ax.bar(x+(j-.5)*.32,values,.30,color=[COLORS[k] for k in METHODS],alpha=.4 if j==0 else .95,
               hatch='//' if j==0 else None,label=str(budget)+' tests',edgecolor='white',lw=.5)
    ax.set(xticks=x,xticklabels=list(METHODS),ylabel='Failed paid tests [%]',ylim=(0,18))
    ax.legend(ncol=2,loc='upper left',handlelength=1.,columnspacing=.7)
    ax.grid(axis='y',alpha=.15);save(fig,'failed_requests')


def deployment_figures():
    import matplotlib.pyplot as plt
    pairs=pd.read_csv(ROAD/'paired_comparisons.csv')
    primary=pairs[(pairs.candidate=='D_200')&(pairs.cohort=='common_eligible')]
    for metric,suffix,label,name in [('J','pooled','Cost change [%]','deployment_cost'),
            ('rmse_y','delta','RMSE change [cm]','deployment_tracking'),
            ('rms_rate_deg_s','pooled','Rate RMS change [%]','deployment_rate')]:
        fig,ax=plt.subplots(figsize=(2.05,2.05))
        for i,reference in enumerate(['E_200','A_200','B_200']):
            r=primary[primary.reference==reference].iloc[0]
            point=r[metric+('_delta' if suffix=='delta' else '_pooled_percent')]
            ax.plot([r[metric+'_'+suffix+'_low'],r[metric+'_'+suffix+'_high']],[i,i],color=COLORS['D'],lw=1.7)
            ax.plot(point,i,'o',color=COLORS['D'],ms=4)
        ax.axvline(0,color='#777777',lw=.7)
        ax.set(yticks=range(3),yticklabels=['D / E','D / A','D / B'],ylim=(2.5,-.5),xlabel=label)
        ax.grid(axis='x',alpha=.15); save(fig,name)
    summary=pd.read_csv(ROAD/'summary.csv');fig,ax=plt.subplots(figsize=(3.5,2.6))
    for method in METHODS:
        rows=[summary[summary['mode']==method+'_'+str(b)].iloc[0] for b in [100,200]]
        x=[100*r.completed_rmse_y for r in rows];y=[r.completed_rms_rate_deg_s for r in rows]
        ax.annotate('',xy=(x[1],y[1]),xytext=(x[0],y[0]),arrowprops=dict(arrowstyle='->',color=COLORS[method],lw=1.2))
        ax.plot(x[0],y[0],'o',color=COLORS[method],mfc='white',ms=4)
        ax.plot(x[1],y[1],'s',color=COLORS[method],label=method,ms=4)
    ax.set(xlabel='Mean tracking RMSE [cm]',ylabel='Mean steering-rate RMS [deg/s]')
    ax.legend(ncol=4,loc='upper right',handlelength=.6,columnspacing=.8)
    save(fig,'budget_tradeoff')
    refs=np.load(ROAD/'references.npz',allow_pickle=False)
    fig,ax=plt.subplots(figsize=(5.0,1.8))
    for route,color,label in [('road_bends',COLORS['D'],'Bends'),('road_lane_changes',COLORS['E'],'Lane changes')]:
        ax.step(refs[route+'_t'][:3600],refs[route+'_context'][:,1],where='post',color=color,lw=1.,label=label)
    ax.set(xlim=(0,180),ylim=(.07,.63),yticks=[.1,.3,.6],xlabel='Time [s]',ylabel='Projected context [Hz]')
    ax.legend(ncol=2,loc='upper right');save(fig,'context_frequency')
    for route,stem in [('road_bends','trace_bends'),('road_lane_changes','trace_lane_changes')]:
        with np.load(ROAD/'traces'/('10100_00_'+route+'_0.npz'),allow_pickle=False) as tr:
            fig,ax=plt.subplots(figsize=(3.15,1.8))
            for index,letter in [(7,'D'),(8,'E')]:
                ax.plot(refs[route+'_t'][:3601],100*tr['ey'][:,index],color=COLORS[letter],lw=.65,label=letter)
            ax.set(xlim=(0,180),xlabel='Time [s]',ylabel='Lateral error [cm]')
            ax.legend(ncol=2,loc='upper right');save(fig,stem)
    refs.close()


def tables():
    summary=pd.read_csv(BO/'budget_summary.csv').query("scope == 'fixed_24_contexts' and queries == 200")
    failure=pd.read_csv(REPO/'docs/analysis/budget_200/failure_windows.csv')
    lines=[r'\begin{tabular}{@{}lrrr@{}}',r'\toprule',r'Method & Success [\%] & Failed tests [\%] & Eligible catalogues\\',r'\midrule']
    for letter,method in METHODS.items():
        r=summary[summary.method==method].iloc[0]
        f=failure[(failure.method==method)&(failure.after_tests==0)&(failure.through_tests==200)].iloc[0]
        lines.append(f'{letter} & {r.context_success_percent:.2f} & {f.failed_request_percent:.2f} & {int(r.complete_eligible_policies)}/90'+r'\\')
    lines.extend([r'\bottomrule',r'\end{tabular}'])
    (GEN/'calibration_table.tex').write_text('\n'.join(lines)+'\n')
    road=pd.read_csv(ROAD/'summary.csv')
    lines=[r'\begin{tabular}{@{}lrrrr@{}}',r'\toprule',r'Method & RMSE [cm] & Rate RMS [$^\circ$/s] & $J$ & Failures\\',r'\midrule']
    for letter in ['factory',*METHODS]:
        r=road[road['mode']==('factory' if letter=='factory' else letter+'_200')].iloc[0]
        lines.append(f'{letter.capitalize() if letter=="factory" else letter} & {100*r.completed_rmse_y:.2f} & {r.completed_rms_rate_deg_s:.3f} & {r.completed_J:.3f} & {int(r.failed)}/360'+r'\\')
    lines.extend([r'\bottomrule',r'\end{tabular}']);(GEN/'driving_table.tex').write_text('\n'.join(lines)+'\n')
    return dict(calibration_rows=summary.to_dict('records'),driving_rows=road.to_dict('records'))


def status(cfg):
    path=GEN/'figure_manifest.json'
    if not path.exists():
        raise RuntimeError('Generate figures first.')
    record=json.loads(path.read_text())
    if record['freeze_sha256']!=sha(LOCK,True) or record['script_sha256']!=sha(Path(__file__),True):
        raise RuntimeError('Regenerate figures after changing their source code or protocol lock.')
    for name,expected in record['outputs'].items():
        if not (REPO/name).exists() or sha(REPO/name)!=expected:
            raise RuntimeError('A figure/table is missing or changed: '+name)
    print('Publication figures verified: '+str(len(EXPECTED))+' PDFs, editable overview and generated tables.',flush=True)
    return record


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command',nargs='?',default='figures',choices=['figures','check','status','collect'])
    args=parser.parse_args();cfg=check()
    if args.command=='check':return
    if args.command=='figures':
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        plt.rcParams.update({'font.size':8,'axes.labelsize':8,'legend.fontsize':7,
            'xtick.labelsize':7,'ytick.labelsize':7,'pdf.fonttype':42,
            'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.7})
        FIG.mkdir(parents=True,exist_ok=True);GEN.mkdir(parents=True,exist_ok=True)
        overview();tuning_figures();deployment_figures();data=tables()
        paths=[FIG/(name+'.pdf') for name in EXPECTED]+[FIG/'overview.drawio',GEN/'calibration_table.tex',GEN/'driving_table.tex']
        record=dict(protocol=cfg['protocol'],freeze_sha256=sha(LOCK,True),script_sha256=sha(Path(__file__),True),
            new_rollouts=0,new_BO_queries=0,new_GP_fits=0,
            figure_names=EXPECTED,output_digests='SHA256 of raw bytes',
            outputs={p.relative_to(REPO).as_posix():sha(p) for p in paths},tables=data)
        (GEN/'figure_manifest.json').write_text(json.dumps(record,indent=2,allow_nan=False)+'\n')
        check();status(cfg)
    else:
        record=status(cfg)
        if args.command=='collect':
            paths=list(record['outputs'])+[(GEN/'figure_manifest.json').relative_to(REPO).as_posix()]
            subprocess.run(['git','add','--sparse','--',*paths],cwd=REPO,check=True)
            print('Staged only the verified publication figures, tables and manifest.')


if __name__=='__main__':
    main()
