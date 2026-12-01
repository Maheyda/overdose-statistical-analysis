"""Statistical analysis of lifetime nonfatal overdose.
Regular-use durations are in years; abstinence is in months.
The combined other-opioid item includes opium and other opioids, including tramadol.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
from warnings import catch_warnings, simplefilter

import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.api as sm
import statsmodels.formula.api as smf
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.metrics import roc_auc_score, brier_score_loss
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.exceptions import ConvergenceWarning

RANDOM_STATE = 20261008
ID = "row_key"
OUTCOME="overdose_count"
AGE="age_years"; MAR="marital_status"; EDU="education_level"; JOB="employment_status"; TREAT="treatment_group"
ALC="years_alcohol"; HER="years_heroin"; OPI="years_other_opioids"; MET="years_nonprescribed_methadone"
SED="years_sedatives"; STIM="years_stimulants"; CAN="years_cannabis"
COCA="years_cocaine"; HALL="years_hallucinogens"
DURATIONS=[HER,OPI,MET,STIM,CAN,ALC]
SEVEN=DURATIONS+[SED]
LABELS={ALC:"Alcohol",HER:"Heroin",OPI:"Opium and other opioids",MET:"Nonprescribed methadone",
        SED:"Sedative pills without prescription",STIM:"Amphetamine/methamphetamine",
        CAN:"Cannabis",COCA:"Cocaine",HALL:"Hallucinogens"}
MODEL_TERMS={"age_years":"Age, per year", "C(marital_status, Treatment(reference=1))[T.2]":"Divorced vs married",
 "C(marital_status, Treatment(reference=1))[T.3]":"Single vs married",
 "C(education_level, Treatment(reference=0))[T.1]":"High school diploma or higher vs below diploma",
 "C(employment_status, Treatment(reference=0))[T.1]":"Employed vs unemployed",
 "non_sed_diversity":"Substance use diversity, per additional group",
 "sedative_any":"History of sedative-pill misuse, yes vs no",
 "max_non_sed_years_10":"Maximum duration, per 10 years",
 "sum_non_sed_years_10":"Summed substance-years, per 10 years",
 "C(treatment_group, Treatment(reference=1))[T.2]":"OAMT vs residential",
 "C(treatment_group, Treatment(reference=1))[T.3]":"Congress 60 vs residential",
 "asi_psychiatric_025":"ASI psychiatric score, per 0.25 unit",
 "asi_employment_025":"ASI employment/support score, per 0.25 unit",
 "asi_legal_025":"ASI legal score, per 0.25 unit",
 "asi_family_025":"ASI family/social score, per 0.25 unit"}
BASE = "age_years + C(marital_status, Treatment(reference=1)) + C(education_level, Treatment(reference=0)) + C(employment_status, Treatment(reference=0))"
M4_SUFFIX=" + non_sed_diversity + sedative_any + max_non_sed_years_10"

def rnd(x,k=2):
    return f"{float(x):.{k}f}"
def fp(p):
    return "<0.001" if p<0.001 else rnd(p,3)
def exp_ci(m,k):
    b=float(m.params[k]); low, high=map(float,m.conf_int().loc[k]);p=float(m.pvalues[k]);
    return {"OR":float(np.exp(b)),"lo":float(np.exp(low)),"hi":float(np.exp(high)),"P":p,
            "formatted":f"{np.exp(b):.2f} ({np.exp(low):.2f}–{np.exp(high):.2f})"}
def lr(m0,m1):
    chi=2*(m1.llf-m0.llf); df=int(round(m1.df_model-m0.df_model)); return {"chi2":float(chi),"df":df,"p":float(stats.chi2.sf(chi,df))}
def fit(formula,df):
    m = smf.logit(formula,data=df).fit(disp=0,maxiter=300)
    if not m.mle_retvals["converged"]:
        raise RuntimeError(f"Nonconvergent model: {formula}")
    return m
def build_sample(original):
    d=original.copy()
    miss_out=d[OUTCOME].isna()
    eligible_out=d.loc[~miss_out].copy()
    # Retain partially recorded histories with documented regular use.
    any_missing=eligible_out[SEVEN].isna().any(axis=1)
    missing_rows=eligible_out.loc[any_missing].copy()
    has_observed_positive=missing_rows[SEVEN].gt(0).any(axis=1)
    partial_kept=missing_rows.loc[has_observed_positive].copy()
    insufficient=missing_rows.loc[~has_observed_positive].copy()
    eligible=eligible_out.loc[~eligible_out[ID].isin(insufficient[ID])].copy()
    cols=SEVEN
    blank_before=int(eligible[cols].isna().sum().sum())
    # Study-specific recording convention: blank duration entries in retained histories denote non-use.

    eligible[cols]=eligible[cols].fillna(0.0)

    eligible['opioid_any']=eligible[[HER,OPI,MET]].gt(0).any(axis=1).astype(int)
    for k,col in [('stimulant_any',STIM),('cannabis_any',CAN),('alcohol_any',ALC),('sedative_any',SED)]:
        eligible[k]=(eligible[col]>0).astype(int)
    eligible['non_sed_diversity']=eligible[['opioid_any','stimulant_any','cannabis_any','alcohol_any']].sum(axis=1)
    no_group=eligible['non_sed_diversity']==0

    d=eligible.loc[~no_group].copy().reset_index(drop=True)
    d['max_non_sed_years']=d[DURATIONS].max(axis=1)
    d['max_non_sed_years_10']=d['max_non_sed_years']/10
    d['sum_non_sed_years']=d[DURATIONS].sum(axis=1)
    d['sum_non_sed_years_10']=d['sum_non_sed_years']/10
    d['any_overdose']=(d[OUTCOME]>=1).astype(int)
    d['recurrent_overdose']=(d[OUTCOME]>=2).astype(int)
    for k in ['asi_employment','asi_legal','asi_psychiatric','asi_family']:
        if k in d:d[k+'_025']=d[k]/.25
    n=len(d)

    # Complete-record cohort retained for sample-flow accounting
    original_complete=d.loc[~d[ID].isin(partial_kept[ID])].copy()

    flow={'entered_parent':623,'baseline_after_quality_control':515,'parent_quality_exclusions':108,
          'missing_overdose':int(miss_out.sum()),'incomplete_use_histories_excluded':int(len(insufficient)),
          'excluded_for_insufficient_essential_data':int(miss_out.sum()+len(insufficient)),
          'retained_partial_records':int(len(partial_kept)),'zero_replaced_cells':blank_before,
          'otherwise_eligible_before_subgroup_criterion':int(len(eligible)),
          'no_selected_substance_group':int(no_group.sum()),
          'final_N':n,'any_overdose_N':int(d.any_overdose.sum()),
          'recurrent_overdose_N':int(d.recurrent_overdose.sum()),
          'original_complete_record_N':len(original_complete),
          'treatment_counts':{str(k):int(v) for k,v in d[TREAT].value_counts().sort_index().items()},
          'outcome_by_treatment':{str(k):int(v) for k,v in d.groupby(TREAT).any_overdose.sum().items()},
          'eligibility_rule':'Seven ASI use-duration blanks recoded to 0 ONLY in five partially recorded histories with observed positive use; six without observed positive use excluded.'}
    # no ID export except internal computation
    return d,original_complete,flow

def continuous_summary(s,mode='mean'):
    s=pd.to_numeric(s,errors='coerce').dropna()
    if len(s)==0:return '—'
    if mode=='mean':return f'{s.mean():.1f} ({s.std(ddof=1):.1f})'
    a,b,c=np.quantile(s,[.25,.5,.75]);
    if mode=='psych':return f'{b:.3f} ({a:.3f}–{c:.3f})'
    return f'{b:.0f} ({a:.0f}–{c:.0f})'
def n_pct(series):
    return f'{int(series.sum())} ({100*series.mean():.1f})' if len(series) else '—'
def compare_categorical(x,y):
    z=pd.crosstab(x,y)
    if min(z.shape)<2:return np.nan
    _,p,_,exp=stats.chi2_contingency(z)
    if z.shape==(2,2) and exp.min()<5: return float(stats.fisher_exact(z)[1])
    return float(p)
def compare_cont(x,y,kind='mw'):
    a=x[y==0].dropna();b=x[y==1].dropna()
    return float(stats.ttest_ind(a,b,equal_var=False)[1] if kind=='t' else stats.mannwhitneyu(a,b,alternative='two-sided')[1])
def table_1(d):
    g0=d[d.any_overdose==0];g1=d[d.any_overdose==1]
    rows=[]
    def add(label, col=None, kind='cat',which=None):
        if col is None:rows.append({'Characteristic':label,'No overdose': '', 'Lifetime overdose':'','P':''});return
        if which is not None:
            vals=[x[col].eq(which) for x in (g0,g1)];total=d[col].eq(which)
            rows.append({'Characteristic':label,'No overdose':n_pct(vals[0]),'Lifetime overdose':n_pct(vals[1]),'P':''});return
        if kind=='cat':
            p=compare_categorical(d[col],d.any_overdose); vals=['',''] if col in (MAR,TREAT) else [n_pct(x[col]) for x in [g0,g1]]
        elif kind in ('t','mw','psych'):
            p=compare_cont(d[col],d.any_overdose,'t' if kind=='t' else 'mw')
            vals=[continuous_summary(x[col], 'mean' if kind=='t' else ('psych' if kind=='psych' else 'median')) for x in [g0,g1]]
        rows.append({'Characteristic':label,'No overdose':vals[0], 'Lifetime overdose':vals[1],'P':fp(p)})
    add('Demographic characteristics')
    add('Age, years, mean (SD)',AGE,'t')
    add('Marital status, n (%)',MAR)
    for n,k in [('Married',1),('Divorced',2),('Single',3)]:add('  '+n,MAR,which=k)
    add('High school diploma or higher, n (%)',EDU)
    add('Employed, n (%)',JOB)
    add('Treatment modality, n (%)',TREAT)
    for n,k in [('Residential treatment',1),('OAMT',2),('Congress 60',3)]:add('  '+n,TREAT,which=k)
    add('Regular substance-use history')
    for name,k in [('Opioids, n (%)','opioid_any'),('Stimulants, n (%)','stimulant_any'),('Cannabis, n (%)','cannabis_any'),('Alcohol, n (%)','alcohol_any'),('History of sedative-pill misuse, n (%)','sedative_any')]:add(name,k)
    add('Primary substance history measures')
    add('Substance use diversity, median (IQR)','non_sed_diversity','mw')
    add('Maximum duration of regular use, years, median (IQR)','max_non_sed_years','mw')
    add('Clinical characteristics at baseline')
    add('ASI-5 psychiatric composite score, median (IQR)','asi_psychiatric','psych')
    return pd.DataFrame(rows)

def primary_models(d):
    formulas={'M1':'any_overdose ~ '+BASE}
    formulas['M2']=formulas['M1']+' + non_sed_diversity'
    formulas['M3']=formulas['M2']+' + sedative_any'
    formulas['M4']=formulas['M3']+' + max_non_sed_years_10'
    m={key:fit(f,d) for key,f in formulas.items()}
    return m,formulas

def table_2(models):
    term_order=[AGE, 'C(marital_status, Treatment(reference=1))[T.2]', 'C(marital_status, Treatment(reference=1))[T.3]',
                'C(education_level, Treatment(reference=0))[T.1]', 'C(employment_status, Treatment(reference=0))[T.1]',
                'non_sed_diversity','sedative_any','max_non_sed_years_10']
    rows=[]
    for t in term_order:
        row={'Predictor':MODEL_TERMS.get(t,t)}
        for k,m in models.items():row[k]=exp_ci(m,t)['formatted'] if t in m.params else '—'
        rows.append(row)
    fit_rows=[]; prev=None
    for name,m in models.items():
        a=lr(prev,m) if prev else None
        fit_rows.append({'Model':name,'AIC':float(m.aic), 'LL':float(m.llf),
                         'LR_chi2':a['chi2'] if a else None, 'LR_df':a['df'] if a else None,'LR_p':a['p'] if a else None})
        prev=m
    return pd.DataFrame(rows),pd.DataFrame(fit_rows)

def sensitivity_models(d):
    f0='any_overdose ~ '+BASE+' + non_sed_diversity + sedative_any'
    out={'Summed six substance-years':(fit(f0+' + sum_non_sed_years_10',d),d,'sum_non_sed_years_10')}
    out['Two or more overdoses']=(fit('recurrent_overdose ~ '+BASE+M4_SUFFIX,d),d,'max_non_sed_years_10')
    return out

def coefficient_rows(name,m):
    return [{'Model':name,'Term':MODEL_TERMS.get(k,k), 'raw_term':k, **exp_ci(m,k)} for k in m.params.index if k!='Intercept']

def s2(d):
    rows=[]
    for k in [ALC,HER,OPI,MET,SED,COCA,STIM,CAN,HALL]:
        x=d[k].dropna(); xp=x[x>0]
        rows.append({'Substance':LABELS[k],'N_with_observed_duration':len(x),
                     'Regular_use_n':len(xp),'Regular_use_pct':100*len(xp)/len(x) if len(x) else 0,
                     'Among_users_median_IQR_years':continuous_summary(xp,'median'),
                     'Maximum_years':float(x.max()) if len(x) else np.nan})
    return pd.DataFrame(rows)

def s7(d):
    out=[]
    for c in [1,2,3,4]:
      for sed in [0,1]:
        g=d[(d.non_sed_diversity==c)&(d.sedative_any==sed)];n=len(g);yes=int(g.any_overdose.sum())
        lo,hi=sm.stats.proportion_confint(yes,n,alpha=.05,method='wilson') if n else (np.nan,np.nan)
        out.append({'Substance_groups':c,'Sedative_misuse':sed,'N':n,'Overdose_n':yes,
                    'Proportion':yes/n if n else np.nan,'Wilson95_low':lo,'Wilson95_high':hi})
    return pd.DataFrame(out)

def interactions(d,m4):
    rows=[]
    for term in ['sedative_any:max_non_sed_years_10','sedative_any:non_sed_diversity']:
        m=fit('any_overdose ~ '+BASE+M4_SUFFIX+' + '+term,d)
        res=lr(m4,m)
        rows.append({'Interaction':term,'OR':exp_ci(m,term)['formatted'],**res})
    return pd.DataFrame(rows)

def exploratory_asi(d,m4):
    reports=[]
    for k in ['asi_psychiatric','asi_employment','asi_legal','asi_family']:
        if k not in d:continue
        dm=d.dropna(subset=[k+'_025'])
        m=fit('any_overdose ~ '+BASE+M4_SUFFIX+' + '+k+'_025',dm)
        info=exp_ci(m,k+'_025')
        lrinfo=lr(fit('any_overdose ~ '+BASE+M4_SUFFIX,dm),m)
        reports.append({'Domain':k,'N':len(dm),'aOR_per_025':info['formatted'],'P':info['P'],
                        'AIC':m.aic,'LR_p':lrinfo['p'],
                        'Diversity':exp_ci(m,'non_sed_diversity')['formatted'],
                        'Sedative':exp_ci(m,'sedative_any')['formatted'],
                        'Duration':exp_ci(m,'max_non_sed_years_10')['formatted']})
    psych=fit('any_overdose ~ '+BASE+M4_SUFFIX+' + asi_psychiatric_025',d)
    return pd.DataFrame(reports),psych

def cv_design(d):
    # Fixed one-hot columns; scaling is fitted separately within each training fold.
    X=pd.DataFrame({'age_years':d[AGE].astype(float), 'Marital_divorced':(d[MAR]==2).astype(int),
                    'Marital_single':(d[MAR]==3).astype(int), 'Higher_education':(d[EDU]==1).astype(int),
                    'Employed':(d[JOB]==1).astype(int),
                    'Diversity':d['non_sed_diversity'].astype(float),
                    'Sedative':d['sedative_any'].astype(float),
                    'Maximum_years10':d['max_non_sed_years_10'].astype(float),
                    'Psychiatric025':d['asi_psychiatric_025'].astype(float)})
    columns={'M1':X.columns[:5], 'M2':X.columns[:6], 'M3':X.columns[:7],
             'M4':X.columns[:8], 'E1':X.columns[:9]}
    return X,columns

def fold_predict(train_x, train_y, test_x, audit):
    scaler = StandardScaler().fit(train_x)
    train_x = scaler.transform(train_x)
    test_x = scaler.transform(test_x)
    for solver in ('lbfgs', 'newton-cg'):
        try:
            with catch_warnings():
                simplefilter('error', ConvergenceWarning)
                model = LogisticRegression(penalty=None, solver=solver, max_iter=3000, tol=1e-8)
                model.fit(train_x, train_y)
            pred = model.predict_proba(test_x)[:, 1]
            if not np.isfinite(pred).all():
                raise FloatingPointError('Nonfinite probabilities')
            audit[solver] += 1
            return pred
        except (ConvergenceWarning, FloatingPointError, np.linalg.LinAlgError):
            audit[solver + '_failed'] += 1
    raise RuntimeError('Both unpenalized logistic solvers failed; no incomplete bootstrap result is accepted.')

def cv_predict(d,seed=RANDOM_STATE,repeats=20,folds=5,audit=None):
    if audit is None:
        audit = dict.fromkeys(['lbfgs','newton-cg','lbfgs_failed','newton-cg_failed'],0)
    X,cols=cv_design(d);Y=d['any_overdose'].to_numpy(dtype=int);n=len(Y)
    pred={k:np.zeros(n,float) for k in cols}
    counts=np.zeros(n,int)
    splits=RepeatedStratifiedKFold(n_splits=folds,n_repeats=repeats,random_state=seed)
    for i,(train,test) in enumerate(splits.split(X,Y)):
        counts[test]+=1
        for name,selected in cols.items():
            # Unpenalized MLE logistic regression, consistent with statsmodels.
            pred[name][test]+=fold_predict(X.iloc[train][selected],Y[train],X.iloc[test][selected],audit)

    for k in pred:pred[k]/=counts
    stats_df=pd.DataFrame([{'Model':k,'AUC':roc_auc_score(Y,p),'Brier':brier_score_loss(Y,p)} for k,p in pred.items()])
    return pred,stats_df

def conditional_bootstrap(d,preds,B=2000,seed=RANDOM_STATE+10):
    y=d['any_overdose'].to_numpy(int); rng=np.random.default_rng(seed);n=len(y)
    observed={k:roc_auc_score(y,p) for k,p in preds.items()}
    samples={k:[] for k in preds}; comparisons=['M2_vs_M1','M3_vs_M2','M4_vs_M3','M4_vs_M2','E1_vs_M4']; diffs={k:[] for k in comparisons}
    for _ in range(B):
        ix=rng.integers(0,n,n);yy=y[ix]
        if len(np.unique(yy))<2:continue
        vals={k:roc_auc_score(yy,p[ix]) for k,p in preds.items()}
        for k,v in vals.items():samples[k].append(v)
        # Paired differences: preserve the same participant indices for each model.
        for contrast in comparisons:
            new,baseline=contrast.split('_vs_')
            diffs[contrast].append(vals[new]-vals[baseline])
    out=[]
    for k in preds:
        lo,hi=np.quantile(samples[k],[.025,.975]);out.append({'Model':k,'AUC':observed[k], 'CI_low':lo,'CI_high':hi,
                                               'Brier':brier_score_loss(y,preds[k])})
    dif=[]
    for name,vals in diffs.items():
        target,baseline=name.split('_vs_')
        lo,hi=np.quantile(vals,[.025,.975]);dif.append({'Comparison':name,'Delta_AUC':observed[target]-observed[baseline],
                                                        'CI_low':lo,'CI_high':hi})
    return pd.DataFrame(out),pd.DataFrame(dif)

def run_analysis(data, output_dir, bootstrap=1000):
    from statsmodels.stats.multitest import multipletests
    from sklearn.model_selection import StratifiedGroupKFold
    from scipy.special import logit
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    required = [OUTCOME, AGE, MAR, EDU, JOB, TREAT, *SEVEN, COCA, HALL,
                'asi_employment', 'asi_legal', 'asi_psychiatric', 'asi_family',
                'cluster_id', 'route_code', 'abstinence_months']
    missing = [c for c in required if c not in data.columns]
    if missing:
        raise ValueError(f"Missing standardized input fields: {missing}")
    original = data[required].copy().reset_index(drop=True)
    original[ID] = np.arange(len(original))
    for c in original.columns.difference([ID]):
        original[c] = pd.to_numeric(original[c], errors='coerce')
    d,cc,flow=build_sample(original); (out/'flow.json').write_text(json.dumps(flow,indent=2),encoding='utf-8')
    f='any_overdose ~ '+BASE+M4_SUFFIX; rows=[]; comparisons=[]
    def run(name,formula,data,cluster=False):
        m=smf.logit(formula,data=data,missing='raise').fit(disp=0,maxiter=300,**({'cov_type':'cluster','cov_kwds':{'groups':data.cluster_id,'use_correction':True,'df_correction':True},'use_t':True} if cluster else {}))
        if not m.mle_retvals['converged']: raise RuntimeError(name+' failed convergence')
        for r in coefficient_rows(name,m): rows.append(dict(r,N=len(data),Events=int(m.model.endog.sum()),AIC=m.aic,clusters=data.cluster_id.nunique() if cluster else None))
        return m
    m=run('M4',f,d)
    d['diversity5']=d.non_sed_diversity+d.sedative_any
    f5='any_overdose ~ '+BASE+' + diversity5 + max_non_sed_years_10'
    a=run('Five groups only',f5,d); b=run('Five groups plus sedatives',f5+' + sedative_any',d)

    comparisons.append(dict(test='Sedative specificity',**lr(a,b)))
    run('Opioid history subgroup',f,d[d.opioid_any.eq(1)])
    run('Treatment adjusted',f+' + C(treatment_group, Treatment(reference=1))',d)
    d['injection']=d.route_code.map({1:0,2:0,3:0,4:1,5:1}); q=d.dropna(subset=['injection'])
    run('Injection same sample M4',f,q); run('Injection adjusted',f+' + injection',q)
    # Abstinence recorded in months; timing relative to overdose unknown.
    d['abstinence_12months']=d.abstinence_months/12
    q=d.dropna(subset=['abstinence_12months']); run('Abstinence same sample M4',f,q); run('Abstinence adjusted per 12 months',f+' + abstinence_12months',q)
    q=d.dropna(subset=['injection','abstinence_12months']); run('Joint same sample M4',f,q); run('Joint injection and abstinence',f+' + injection + abstinence_12months',q)
    q=d.dropna(subset=['cluster_id']); run('Center same sample M4',f,q); run('Center cluster robust t',f,q,True)
    models,_=primary_models(d)
    t2,t2fit=table_2(models)
    for name,table in [('Table1',table_1(d)),('Table2_Coefficients',t2),('Table2_ModelFit',t2fit),('S2_Substances',s2(d)),('S7_UnadjustedStrata',s7(d)),('S6_Interactions',interactions(d,m))]:
        table.to_csv(out/(name+'.csv'),index=False)
    for name,(model,dd,duration) in sensitivity_models(d).items():
        for r in coefficient_rows(name,model): rows.append(dict(r,N=len(dd),Events=int(model.model.endog.sum()),AIC=model.aic))
    pd.DataFrame(rows).to_csv(out/'regression.csv',index=False); pd.DataFrame(comparisons).to_csv(out/'LR_tests.csv',index=False)
    original['route_code']=original.route_code.replace(0,np.nan)
    original['included']=original[ID].isin(d[ID]).astype(int); sel=[]
    for c in [AGE,MAR,EDU,JOB,TREAT,'asi_psychiatric','route_code']+SEVEN:
        for k,g in original.groupby('included'):
            s=g[c]; r={'variable':c,'included':k,'N':len(g),'observed':s.notna().sum(),'missing':s.isna().sum()}
            if c in [MAR,EDU,JOB,TREAT,'route_code']: r['counts']=str(s.value_counts().to_dict())
            else: r.update(mean=s.mean(),sd=s.std(),median=s.median(),q1=s.quantile(.25),q3=s.quantile(.75))
            sel.append(r)
    pd.DataFrame(sel).to_csv(out/'selection_comparison.csv',index=False)
    asi,_=exploratory_asi(d,m); asi['Holm_P']=multipletests(asi.P,method='holm')[1]; asi.to_csv(out/'ASI_Holm.csv',index=False)
    cv_audit=dict.fromkeys(["lbfgs","newton-cg","lbfgs_failed","newton-cg_failed"],0)
    boot_audit=cv_audit.copy()
    preds,metrics=cv_predict(d,audit=cv_audit); metrics.to_csv(out/'CV_metrics.csv',index=False)
    perf,delta=conditional_bootstrap(d,preds,B=2000)
    perf.to_csv(out/'CV_conditional_intervals.csv',index=False); delta.to_csv(out/'CV_conditional_delta.csv',index=False)
    cal=[]; cal_bins=[]
    for name,p in preds.items():
        lp=logit(np.clip(p,1e-8,1-1e-8)); y=d.any_overdose.to_numpy(); slope=sm.GLM(y,sm.add_constant(lp),family=sm.families.Binomial()).fit(); intercept=sm.GLM(y,np.ones((len(y),1)),offset=lp,family=sm.families.Binomial()).fit()
        cal.append({'model':name,'intercept':intercept.params[0],'slope':slope.params[1]}); bins=pd.DataFrame({'p':p,'y':y}).groupby(pd.qcut(p,10,duplicates='drop'),observed=True).mean()
        cal_bins.append(bins.reset_index(drop=True).assign(model=name, decile=np.arange(1,len(bins)+1)))
    pd.DataFrame(cal).to_csv(out/'calibration.csv',index=False)
    pd.concat(cal_bins, ignore_index=True).to_csv(out/'calibration_deciles.csv',index=False)
    # Bootstrap entire CV pipeline; duplicate copies of an individual stay in same fold.
    X,cols=cv_design(d); y=d.any_overdose.to_numpy(); rng=np.random.default_rng(RANDOM_STATE); boot=[]
    for i in range(bootstrap):
        ix=rng.integers(0,len(d),len(d)); yy=y[ix]; xx=X.iloc[ix].reset_index(drop=True); pp={k:np.zeros(len(ix)) for k in ['M2','M4']}
        for rep in range(20):
            for tr,te in StratifiedGroupKFold(5,shuffle=True,random_state=RANDOM_STATE+rep).split(xx,yy,groups=ix):
                for k in pp:
                    pp[k][te]+=fold_predict(xx.iloc[tr][cols[k]],yy[tr],xx.iloc[te][cols[k]],boot_audit)/20
        if (i+1)%10==0 or i+1==bootstrap: print(f"Bootstrap {i+1}/{bootstrap}",flush=True)
        a,b=[roc_auc_score(yy,pp[k]) for k in ['M2','M4']]; boot.append({'M2':a,'M4':b,'delta':b-a})
    if boot:
        bt=pd.DataFrame(boot); bt.to_csv(out/'refit_bootstrap_draws.csv',index=False); bt.quantile([.025,.5,.975]).to_csv(out/'refit_bootstrap_intervals.csv')
    (out/'convergence_summary.json').write_text(json.dumps({'CV':cv_audit,'bootstrap':boot_audit},indent=2),encoding='utf-8')
    print('Done:',out)
    return out


def load_input(path):
    """Read a standardized, locally prepared participant-level CSV."""
    return pd.read_csv(path, float_precision='round_trip')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Lifetime nonfatal overdose: statistical analysis')
    parser.add_argument('input', help='Local standardized CSV')
    parser.add_argument('--output', default='analysis_results', help='Local output directory')
    parser.add_argument('--bootstrap', type=int, default=1000, help='Number of full-CV bootstrap resamples')
    args = parser.parse_args()
    run_analysis(load_input(args.input), args.output, bootstrap=args.bootstrap)
