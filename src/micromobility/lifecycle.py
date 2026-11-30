"""Day-ahead serving and chronological champion/challenger comparison."""
import json
import shutil
from datetime import datetime, timezone
import joblib
import numpy as np
import pandas as pd
from .common import load_config,path_from_config,write_json,stable_hash
from .features import load_panel,transform_panel
from .models import model_factories,SeasonalNaive,regression_metrics

def active(config):
    a=path_from_config(config,'artifacts');reg=json.loads((a/'model_registry.json').read_text())
    item=next(v for v in reversed(reg['versions']) if v['version']==reg['active_version'])
    meta=json.loads((a/item['metadata_artifact']).read_text())
    return reg,item,meta,joblib.load(a/item['artifact'])

def forecast_next(config=None):
    config=config or load_config();a=path_from_config(config,'artifacts')
    _,item,meta,model=active(config);panel=load_panel(config)
    last=panel.date.max();target=last+pd.Timedelta(days=1)
    future=pd.DataFrame({'district':sorted(panel.district.unique()),'date':target,'trips':np.nan})
    features=transform_panel(pd.concat([panel,future],ignore_index=True))
    X=features[features.date.eq(target.strftime('%Y-%m-%d'))].copy()
    if len(X)!=panel.district.nunique():raise ValueError('Insufficient history for every district')
    result=X[['date','district']].copy();result['forecast']=np.maximum(0,model.predict(X[meta['features']]))
    result['model_version']=item['version'];result['observed_through']=last.strftime('%Y-%m-%d')
    result.to_csv(a/'future_forecast.csv',index=False)
    write_json(a/'forecast_metadata.json',{'target_date':target.strftime('%Y-%m-%d'),'observed_through':last.strftime('%Y-%m-%d'),'assumption':'Previous-day weather and station measurements. No future actual observations.','model_version':item['version']})
    return result.to_dict('records')

def retrain(config=None,force=False):
    config=config or load_config();a=path_from_config(config,'artifacts')
    reg,item,meta,incumbent=active(config)
    monitoring=json.loads((a/'monitoring.json').read_text())
    if not force and monitoring['action']!='retrain_and_compare':return {'status':'not_required','active_version':reg['active_version']}
    table=pd.read_csv(path_from_config(config,'processed')/'features.csv')
    unseen=sorted(table.loc[table.date>meta['trained_through'],'date'].unique())
    if len(unseen)<42:return {'status':'insufficient_new_dates','required':42,'available':len(unseen)}
    # Candidate sees new history, but neither model sees labels from the gate.
    gate_start=unseen[-30];train=table[table.date<gate_start];gate=table[table.date>=gate_start]
    f=meta['features'];numeric=meta['numeric_features'];cat=meta['categorical_features']
    candidate=SeasonalNaive() if meta['selected_model']=='seasonal_naive' else model_factories(meta['seed'],numeric,cat,meta.get('model_parameters'))[meta['selected_model']]
    candidate.fit(train[f],train.trips)
    old=regression_metrics(gate.trips,incumbent.predict(gate[f]));new=regression_metrics(gate.trips,candidate.predict(gate[f]))
    promote=new['MAE']<old['MAE']*.99
    version='retrain-'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    artifact=f'model_{version}.joblib';metafile=f'metadata_{version}.json'
    joblib.dump(candidate,a/artifact)
    candidate_meta={**meta,'reference_mae':new['MAE'],'model_version':version,'serving_artifact':artifact,'trained_through':train.date.max(),'data_version':stable_hash(table.to_dict('records'))}
    write_json(a/metafile,candidate_meta)
    result={'version':version,'status':'promoted' if promote else 'rejected','gate_start':gate_start,'gate_end':gate.date.max(),'candidate_trained_through':train.date.max(),'incumbent_trained_through':meta['trained_through'],'incumbent_metrics':old,'candidate_metrics':new,'rule':'Candidate MAE at least 1% lower on the same 30 unseen dates','artifact':artifact,'metadata_artifact':metafile}
    entry={**result,'model':meta['selected_model'],'features':f}
    if promote:
        item['status']='archived';entry['status']='production';reg['active_version']=version
        shutil.copy2(a/artifact,a/'model.joblib');write_json(a/'model_metadata.json',candidate_meta)
    reg['versions'].append(entry);write_json(a/'model_registry.json',reg);write_json(a/'retraining.json',result)
    with (a/'retraining_log.jsonl').open('a') as h:h.write(json.dumps(result)+'\n')
    return result

def rollback(config=None):
    config=config or load_config();a=path_from_config(config,'artifacts');reg,current,meta,model=active(config)
    candidates=[v for v in reg['versions'] if v.get('status')=='archived' and v.get('metadata_artifact') and (a/v['artifact']).exists()]
    if not candidates:return {'status':'no_previous_version'}
    previous=candidates[-1];previous_meta=json.loads((a/previous['metadata_artifact']).read_text())
    # Validate both files before changing the active version.
    joblib.load(a/previous['artifact'])
    current['status']='rolled_back';previous['status']='production';reg['active_version']=previous['version']
    shutil.copy2(a/previous['artifact'],a/'model.joblib');write_json(a/'model_metadata.json',previous_meta);write_json(a/'model_registry.json',reg)
    return {'status':'rolled_back','active_version':previous['version']}
