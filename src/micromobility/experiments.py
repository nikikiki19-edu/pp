"""Bounded temporal hyperparameter search and snapshot replay."""
import copy,json,tempfile,shutil
from pathlib import Path
import numpy as np
import pandas as pd
from .common import load_config,path_from_config,write_json
from .models import model_factories,time_split,regression_metrics,train_models,_select_features

def tune(config=None):
    config=copy.deepcopy(config or load_config());a=path_from_config(config,'artifacts')
    table=pd.read_csv(path_from_config(config,'processed')/'features.csv')
    meta=json.loads((path_from_config(config,'processed')/'feature_metadata.json').read_text())
    train,val,test=time_split(table,config)
    numeric=_select_features(train,meta['numeric'],'trips',a);cat=meta['categorical'];f=numeric+cat
    grid={'ridge':[{'alpha':1.0},{'alpha':10.0}], 'random_forest':[{'max_depth':8},{'max_depth':None}], 'hist_gradient_boosting':[{'max_leaf_nodes':12},{'max_leaf_nodes':24}]}
    rows=[];best={}
    for name, candidates in grid.items():
        for params in candidates:
            model=model_factories(config['seed'],numeric,cat,{name:params})[name]
            model.fit(train[f],train.trips)
            score=regression_metrics(val.trips,model.predict(val[f]))
            rows.append({'model':name,'parameters':json.dumps(params,sort_keys=True),'MAE':score['MAE'],'RMSE':score['RMSE']})
        winner=min([r for r in rows if r['model']==name],key=lambda x:x['MAE']);best[name]=json.loads(winner['parameters'])
    pd.DataFrame(rows).to_csv(a/'search_results.csv',index=False)
    config['model_parameters']=best
    write_json(a/'search_summary.json',{'budget':6,'evaluated':len(rows),'validation_start':val.date.min(),'validation_end':val.date.max(),'holdout_used':False,'best':best})
    return config

def replay(experiment_id,config=None):
    config=config or load_config();a=path_from_config(config,'artifacts')
    # IDs cannot escape the snapshot directory.
    if Path(experiment_id).name!=experiment_id:raise ValueError('Invalid experiment ID')
    snapshot=a/'experiments'/experiment_id
    original=json.loads((snapshot/'experiment.json').read_text());cfg=copy.deepcopy(original['config'])
    with tempfile.TemporaryDirectory() as tmp:
        cfg['paths']['processed']=str(snapshot.resolve());cfg['paths']['artifacts']=tmp
        result=train_models(cfg)
    errors=[abs(original['metrics'][name][part][metric]-result['metrics'][name][part][metric]) for name in original['metrics'] for part in ['validation','holdout'] for metric in ['MAE','RMSE','WAPE','MAPE']]
    report={'experiment_id':experiment_id,'max_metric_difference':max(errors),'matched':bool(max(errors)<1e-8),'active_model_unchanged':True}
    write_json(a/'replay_result.json',report)
    if not report['matched']:raise AssertionError(report)
    return report
