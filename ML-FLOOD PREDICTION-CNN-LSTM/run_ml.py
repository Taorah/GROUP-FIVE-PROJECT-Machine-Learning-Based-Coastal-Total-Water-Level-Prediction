"""Python translation of Improved_LSTM.m: only architecture/sweep and event extension.
All input windows end at t-1, target is r(t), as in MATLAB.
"""
import argparse, os, time, json, random
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.patches import FancyBboxPatch
from sklearn.ensemble import RandomForestRegressor
import joblib
import torch
from torch import nn
from torch.utils.data import TensorDataset, DataLoader

ROOT=Path(__file__).resolve().parent
NOAA='noaa_8729108_Panama_City_MSL_19900101_to_20201231_TWL_TIDE_SURGE_merged.csv'
ADC='Panama_City_Station_303_Tide_NTR.csv'
WINDOWS=(24,48,72); RATES=(.001,.003); SEED=42
EPOCHS=15; BATCH=256; HIDDEN=120; TREES=200
THRESHOLDS=(.722,1.018,1.392)
EVENTS=('2018-10-10','2017-10-08')
COLORS={'Observed':'#171717','Linear':'#df2525','Bagged Tree':'#2355c6','CNN-LSTM':'#10883d'}
plt.rcParams.update({'font.size':14,'axes.labelsize':14,'axes.titlesize':14,'xtick.labelsize':14,'ytick.labelsize':14,'legend.fontsize':14,'figure.titlesize':14,'pdf.fonttype':42,'svg.fonttype':'none'})

def load_data(path):
    # NOAA: timestamp, observed TWL (training target), predicted astronomical tide.
    n = pd.read_csv(path / NOAA, usecols=['time', 'TWL', 'tide'])
    # ADCIRC: timestamp and precomputed NTR ONLY; no model tide or coupled TWL.
    a = pd.read_csv(path / ADC, usecols=['Datetime', 'NTR'])
    n['time']=pd.to_datetime(n.time,format='%m/%d/%Y %H:%M'); a['time']=pd.to_datetime(a.pop('Datetime'),format='%m/%d/%Y %H:%M')
    for z in (n,a):
        assert not z.time.duplicated().any(), 'Duplicate timestamps'
        assert (z.time==z.time.dt.floor('h')).all(), 'Non-hourly timestamps'
    d=n.merge(a,on='time',how='inner').set_index('time').sort_index().loc['1990-01-01':'2020-01-01 00:00'].rename(columns={'TWL':'Observed','tide':'tide','NTR':'ntr'})
    d=d.reindex(pd.date_range(d.index.min(),d.index.max(),freq='h')).replace([np.inf,-np.inf],np.nan)
    d['Linear']=d.tide+d.ntr; d['r']=d.Observed-d.Linear
    print('Hourly overlap:',d.index.min(),d.index.max(), 'missing labels:',d.Observed.isna().sum(),flush=True)
    return d

def eligible(d,w):
    # Never bridge missing rows. Keep target and history within one split.
    ok=d[['tide','ntr','Observed']].notna().all(axis=1)
    past=ok.shift(1,fill_value=False).rolling(w,min_periods=w).sum().eq(w)
    return np.flatnonzero((ok & past).to_numpy())

def tree_features(d,ix):
    x=d[['tide','ntr']].to_numpy(); return np.concatenate([x[ix-k] for k in (0,1,3)],axis=1)

def seq(d,ix,w):
    x=d[['tide','ntr']].to_numpy(dtype=np.float32)
    return x[ix[:,None]-np.arange(w,0,-1)[None,:]]

class CNNLSTM(nn.Module):
    def __init__(self,hidden=HIDDEN):
        super().__init__()
        self.conv=nn.Sequential(nn.Conv1d(2,32,3,padding=1),nn.ReLU())
        self.lstm=nn.LSTM(32,hidden,batch_first=True)
        self.head=nn.Sequential(nn.Dropout(.2),nn.Linear(hidden,60),nn.ReLU(),nn.Linear(60,1))
    def forward(self,x):
        x=self.conv(x.transpose(1,2)).transpose(1,2)
        _,(h,_)=self.lstm(x)
        return self.head(h[-1]).squeeze(-1)

def seed():
    random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(SEED)

def train_nn(train,ix,w,lr,device,epochs,hidden):
    seed(); model=CNNLSTM(hidden).to(device); opt=torch.optim.Adam(model.parameters(),lr=lr)
    ds=TensorDataset(torch.from_numpy(seq(train,ix,w)),torch.tensor(train.r.to_numpy()[ix],dtype=torch.float32))
    loader=DataLoader(ds,batch_size=BATCH,shuffle=True,generator=torch.Generator().manual_seed(SEED))
    history=[]; start=time.perf_counter()
    for ep in range(1,epochs+1):
        model.train(); s=0.; n=0
        for xb,yb in loader:
            xb,yb=xb.to(device),yb.to(device); opt.zero_grad(); loss=nn.functional.mse_loss(model(xb),yb); loss.backward(); opt.step()
            s+=loss.item()*len(xb); n+=len(xb)
        if not np.isfinite(s): raise RuntimeError('Nonfinite training loss')
        history.append({'epoch':ep,'MSE_m2':s/n,'RMSE_m':np.sqrt(s/n)})
        print(f'LR={lr:g} W={w} epoch {ep}/{epochs} RMSE={np.sqrt(s/n):.5f}',flush=True)
    return model,pd.DataFrame(history),time.perf_counter()-start

def predict(model,d,ix,w,device):
    model.eval(); result=[]
    with torch.inference_mode():
        for k in range(0,len(ix),1024):
            result.append(model(torch.from_numpy(seq(d,ix[k:k+1024],w)).to(device)).cpu().numpy())
    return np.concatenate(result)

def stats(y,p):
    y,p=np.asarray(y),np.asarray(p); e=p-y
    return {'RMSE (m)':np.sqrt(np.mean(e**2)), 'Correlation':np.corrcoef(y,p)[0,1] if len(y)>1 and np.std(y)>0 and np.std(p)>0 else np.nan,'MAE (m)':np.mean(abs(e))}

def savefig(f,out,name):
    f.savefig(out/(name+'.png'),dpi=300,bbox_inches='tight'); f.savefig(out/(name+'.pdf'),bbox_inches='tight'); plt.close(f)

def training_figure(train,out):
    f,axs=plt.subplots(3,1,figsize=(12,8),sharex=True,layout='constrained')
    for ax,c,title,ylabel,color in zip(axs,['tide','ntr','Observed'],['Tide from Training Set','NTR from Training Set','Total Water Level from Training Set'],['Tide (m)','NTR (m)','TWL (m MSL)'],['b','r','k']):
        ax.plot(train.index,train[c],color,lw=.45,rasterized=True); ax.set(title=title,ylabel=ylabel); ax.grid(alpha=.2)
    axs[-1].set_xlabel('Time'); savefig(f,out,'Figure_2_Training_dataset')

def diagram(out,name,labels,title):
    f,ax=plt.subplots(figsize=(9,1.0*len(labels)+1.5)); ax.set(xlim=(0,1),ylim=(0,len(labels)),title=title); ax.axis('off')
    for i,label in enumerate(labels):
        y=len(labels)-i-.8
        ax.add_patch(FancyBboxPatch((.12,y),.76,.62,boxstyle='round,pad=.02',fc='#e1eaf4',ec='#325982')); ax.text(.5,y+.31,label,ha='center',va='center',fontsize=14)
        if i<len(labels)-1: ax.annotate('',(.5,y-.36),(.5,y),arrowprops={'arrowstyle':'->','color':'#444'})
    savefig(f,out,name)

def report_plots(p,out):
    grid=p.reindex(pd.date_range(p.index.min(),p.index.max(),freq='h'))
    f,ax=plt.subplots(figsize=(12,6),layout='constrained')
    for c in p: ax.plot(grid.index,grid[c],color=COLORS[c],lw=.65 if c!='Observed' else .85,label=c,rasterized=True)
    ax.set(title='TWL Comparison: Observed vs Linear vs Bagged vs CNN-LSTM',xlabel='Time',ylabel='Water Level (m MSL)'); ax.grid(alpha=.25); ax.legend(loc='upper right'); savefig(f,out,'Figure_4_TWL_comparison')
    f,ax=plt.subplots(figsize=(8,7),layout='constrained')
    for c in p.columns[1:]: ax.scatter(p.Observed,p[c],s=5,color=COLORS[c],label=c,rasterized=True,alpha=.6)
    lo,hi=p.min().min(),p.max().max(); pad=.03*(hi-lo); lim=(lo-pad,hi+pad)
    ax.plot(lim,lim,'k--',label='1:1 Line'); ax.set(xlim=lim,ylim=lim,xlabel='Observed TWL (m MSL)',ylabel='Predicted TWL (m MSL)',title='Observed vs Predicted TWL'); ax.set_aspect('equal'); ax.grid(alpha=.25); ax.legend(loc='upper left'); savefig(f,out,'Figure_5_Observed_vs_predicted')

def table_image(df,out,name):
    f,ax=plt.subplots(figsize=(10,1.2+.55*len(df)),layout='constrained'); ax.axis('off')
    cells=[[f'{v:.3f}' if isinstance(v,(float,np.floating)) else str(v) for v in row] for row in df.itertuples(index=False,name=None)]
    tab=ax.table(cellText=cells,colLabels=list(df.columns),cellLoc='center',loc='center',colWidths=[.46]+[.54/(len(df.columns)-1)]*(len(df.columns)-1)); tab.auto_set_font_size(False); tab.set_fontsize(14); tab.scale(1,1.65)
    for (i,j),cell in tab.get_celld().items():
        if i==0: cell.set_facecolor('#e1eaf4'); cell.set_text_props(weight='bold')
    savefig(f,out,name)

def extreme_events(p,test,out):
    rows=[]
    for i,day in enumerate(EVENTS,1):
        # Center on the actual observed peak on the fixed date, not model output.
        daily=test.loc[day,'Observed'].dropna(); peak=daily.idxmax(); start=peak-pd.Timedelta(hours=48); end=peak+pd.Timedelta(hours=48)
        z=p.loc[start:end]; grid=z.reindex(pd.date_range(start,end,freq='h')); assert len(z)>0
        f,ax=plt.subplots(figsize=(13,6),layout='constrained')
        for c in p: ax.plot(grid.index,grid[c],color=COLORS[c],lw=2.5 if c=='Observed' else 1.8,label='NOAA Observed' if c=='Observed' else c)
        for h,label,color in zip(THRESHOLDS,['Minor flooding','Moderate flooding','Major flooding'],['#d88400','#e52d2d','#a11599']):
            ax.axhline(h,color=color,ls='--',lw=.9); ax.text(.995,h+.02,label,color=color,ha='right',va='bottom',transform=ax.get_yaxis_transform())
        ax.axvline(peak,color='gray',ls=':',lw=1); ax.text(peak+pd.Timedelta(hours=3),.98,'Observed peak',rotation=90,va='top',ha='left',transform=ax.get_xaxis_transform())
        ax.set(xlim=(start,end),title=f'Extreme Flooding Event {i} - {peak:%d-%b-%Y}',ylabel='Water Level (m MSL)',xlabel='Time (assumed UTC)'); ax.xaxis.set_major_locator(mdates.DayLocator()); ax.xaxis.set_major_formatter(mdates.DateFormatter('%b %d')); ax.grid(alpha=.25); ax.legend(loc='best'); ax.margins(y=.12)
        savefig(f,out,f'Extreme_Event_{i}_{day}')
        for c in p.columns[1:]:
            y=z.Observed; v=z[c]; rows.append({'Event':day,'Model':c,**stats(y,v),'Observed peak (m)':y.max(),'Predicted peak (m)':v.max(),'Peak error (m)':v.max()-y.max(),'Peak timing error (h)':(v.idxmax()-y.idxmax())/pd.Timedelta(hours=1),'Observed flood hours':int((y>=THRESHOLDS[0]).sum()),'Predicted flood hours':int((v>=THRESHOLDS[0]).sum()),'Paired hours':len(z),'Expected hours':97,'Window start':str(start),'Window end':str(end)})
    return pd.DataFrame(rows)

def run(args):
    seed(); torch.set_num_threads(min(args.cpus,8)); device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if args.require_gpu and device.type!='cuda': raise RuntimeError('CUDA GPU unavailable; check PyTorch installation and Slurm allocation')
    print('Device:',device,flush=True); d=load_data(args.data_dir); train=d.loc[:'2015-12-31 23:00']; test=d.loc['2016-01-01':]; tr=eligible(train,3); te=eligible(test,72)
    print('Tree train:',len(tr),'Common test:',len(te),flush=True)
    # MATLAB fitrensemble Bag defaults: bootstrap, 2 of 6 predictors per split, min leaf 5.
    rng=np.random.default_rng(SEED)
    if args.smoke: tr=np.sort(rng.choice(tr, min(512,len(tr)),replace=False))
    tree=RandomForestRegressor(n_estimators=4 if args.smoke else TREES,min_samples_leaf=5,min_samples_split=10,max_features=2,bootstrap=True,n_jobs=args.cpus,random_state=SEED)
    tree.fit(tree_features(train,tr),train.r.to_numpy()[tr]); base=test.Linear.to_numpy()[te]; p0=pd.DataFrame({'Observed':test.Observed.to_numpy()[te],'Linear':base,'Bagged Tree':base+tree.predict(tree_features(test,te))},index=test.index[te]); p0.index.name='time'
    args.out.mkdir(parents=True,exist_ok=True); joblib.dump(tree,args.out/'bagged_tree.joblib',compress=3)
    for lr in RATES:
        out=args.out/f'lr_{lr:.3f}'; out.mkdir(exist_ok=True); training_figure(train,out)
        diagram(out,'Figure_1_ML_framework',['NOAA tide + ADCIRC NTR; NOAA observed TWL','Hourly synchronization and residual target','Linear superposition | Bagged trees | CNN-LSTM','Reconstruct TWL and evaluate RMSE, correlation, MAE'],'Machine learning framework')
        diagram(out,'Figure_3_CNN_LSTM_framework',['24, 48 or 72 past hourly steps × 2 features','1D convolution (32 filters, kernel 3) + ReLU','Unidirectional LSTM (120 hidden units)','Dropout (0.2) → Dense (60) → ReLU','Dense (1): next-step residual r(t)'],'CNN-LSTM architecture' if not args.smoke else 'Full-run CNN-LSTM architecture')
        summary=[{'Model':c,**stats(p0.Observed,p0[c])} for c in p0.columns[1:]]; all_events=[]; runtimes=[]
        for w in WINDOWS:
            sub=out/f'window_{w}h'; sub.mkdir(exist_ok=True); ix=eligible(train,w)
            if args.smoke: ix=np.sort(rng.choice(ix,min(512,len(ix)),replace=False))
            model,hist,sec=train_nn(train,ix,w,lr,device,1 if args.smoke else EPOCHS,8 if args.smoke else HIDDEN)
            p=p0.copy(); p['CNN-LSTM']=base+predict(model,test,te,w,device)
            p.to_csv(sub/'test_predictions.csv'); hist.to_csv(sub/'training_history.csv',index=False)
            torch.save({'state_dict':{k:v.cpu() for k,v in model.state_dict().items()},'window':w,'lr':lr,'hidden':8 if args.smoke else HIDDEN},sub/'cnn_lstm.pt')
            summary.append({'Model':f'CNN-LSTM ({w} hr window)',**stats(p.Observed,p['CNN-LSTM'])}); runtimes.append({'Window (h)':w,'Training samples':len(ix),'Test samples':len(te),'Training seconds':sec})
            report_plots(p,sub); ev=extreme_events(p,test,sub); ev.to_csv(sub/'Table_2_Extreme_event_performance.csv',index=False); ev.insert(0,'Window (h)',w); all_events.append(ev)
            # Compact report-style table for each specified event, same three metrics.
            for i,day in enumerate(EVENTS,1): table_image(ev.loc[ev.Event==day,['Model','RMSE (m)','Correlation','MAE (m)']],sub,f'Table_2_Event_{i}')
            print('Completed',lr,w,flush=True)
        table=pd.DataFrame(summary); table.to_csv(out/'Table_1_Model_performance.csv',index=False); table_image(table,out,'Table_1_Model_performance'); pd.concat(all_events,ignore_index=True).to_csv(out/'Table_2_All_windows_extreme_events.csv',index=False); pd.DataFrame(runtimes).to_csv(out/'Training_runtime.csv',index=False)
        print(table.to_string(index=False),flush=True)
    (args.out/'run_config.json').write_text(json.dumps({'smoke':args.smoke,'windows':WINDOWS,'learning_rates':RATES,'epochs':1 if args.smoke else EPOCHS,'batch':BATCH,'hidden':8 if args.smoke else HIDDEN,'trees':4 if args.smoke else TREES,'seed':SEED,'device':str(device),'train_end':'2015-12-31 23:00','test_end':str(test.index.max()),'test_hours':len(te),'events':EVENTS,'sequence':'t-W through t-1; target r(t)'},indent=2))

if __name__=='__main__':
    ap=argparse.ArgumentParser(); ap.add_argument('--data-dir',type=Path,default=ROOT); ap.add_argument('--out',type=Path); ap.add_argument('--cpus',type=int,default=int(os.getenv('SLURM_CPUS_PER_TASK','6'))); ap.add_argument('--require-gpu',action='store_true'); ap.add_argument('--smoke',action='store_true'); args=ap.parse_args(); args.out=args.out or ROOT/('results_smoke' if args.smoke else 'results'); run(args)
