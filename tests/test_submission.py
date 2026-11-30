import copy,json,tempfile,shutil,unittest
from pathlib import Path
import pandas as pd
from micromobility.common import load_config,path_from_config
from micromobility.explain import explain_prediction
from micromobility.experiments import replay
from micromobility.monitor import _psi

class SubmissionTests(unittest.TestCase):
 def test_arbitrary_explanation_adds_to_prediction(self):
  c=load_config();t=pd.read_csv(path_from_config(c,'processed')/'features.csv')
  for date,district in [(t.date.min(),t.district.iloc[0]),(t.date.max(),'Центр'),('2026-01-01','Юг')]:
   result=explain_prediction(date,district,c)
   self.assertLess(abs(result['sum_check']),1e-8)
   self.assertAlmostEqual(result['reference_prediction']+sum(x['contribution'] for x in result['contributions']),result['prediction'],places=7)
 def test_psi_counts_outside_reference(self):
  self.assertGreater(_psi(pd.Series(range(100)),pd.Series(range(1000,1100))),1)
 def test_replay_from_snapshot_keeps_active_version(self):
  c=load_config();a=path_from_config(c,'artifacts');before=(a/'model_registry.json').read_bytes()
  experiment=json.loads((a/'metrics.json').read_text())['experiment_id']
  report=replay(experiment,c)
  self.assertTrue(report['matched']);self.assertEqual(before,(a/'model_registry.json').read_bytes())
 def test_search_budget_and_holdout_separation(self):
  a=path_from_config(load_config(),'artifacts');report=json.loads((a/'search_summary.json').read_text())
  self.assertEqual(report['evaluated'],6);self.assertFalse(report['holdout_used'])
  metrics=json.loads((a/'metrics.json').read_text())
  self.assertLess(report['validation_end'],metrics['validation']['holdout_start'])

 def test_rejected_candidate_cannot_replace_production(self):
  from unittest.mock import patch
  from micromobility.lifecycle import active,retrain
  c=copy.deepcopy(load_config())
  with tempfile.TemporaryDirectory() as tmp:
   for key in c['paths']:
    src=path_from_config(load_config(),key);dst=Path(tmp)/key
    shutil.copytree(src,dst);c['paths'][key]=str(dst)
   a=path_from_config(c,'artifacts');registry=json.loads((a/'model_registry.json').read_text())
   initial=next(v for v in reversed(registry['versions']) if v.get('metadata_artifact') and not v['version'].startswith('retrain-'))
   registry['active_version']=initial['version'];initial['status']='production';(a/'model_registry.json').write_text(json.dumps(registry))
   with patch('micromobility.lifecycle.regression_metrics',side_effect=[{'MAE':1.0},{'MAE':2.0}]):
    result=retrain(c,force=True)
   self.assertEqual(result['status'],'rejected');self.assertEqual(active(c)[1]['version'],initial['version'])

 def test_ingest_skips_unchanged_sources_and_isolates_bad_source(self):
  from micromobility.ingest import ingest_sources
  c=copy.deepcopy(load_config())
  with tempfile.TemporaryDirectory() as tmp:
   for key in c['paths']:
    src=path_from_config(load_config(),key);dst=Path(tmp)/key
    shutil.copytree(src,dst);c['paths'][key]=str(dst)
   ingest_sources(c);repeat=ingest_sources(c)
   self.assertTrue(repeat.status.eq('unchanged').all())
   (path_from_config(c,'source')/'event_logs.jsonl').write_text('{bad json')
   failed=ingest_sources(c)
   self.assertEqual(failed.loc[failed.source.eq('event_logs.jsonl'),'status'].iloc[0],'error')
   self.assertEqual(failed.loc[failed.source.eq('event_logs.jsonl'),'attempts'].iloc[0],3)
   self.assertTrue(failed.loc[failed.source.ne('event_logs.jsonl'),'status'].eq('unchanged').all())

 def test_demo_detects_both_distribution_and_quality_change(self):
  from micromobility.monitor import monitor_model
  c=copy.deepcopy(load_config())
  with tempfile.TemporaryDirectory() as tmp:
   for key in c['paths']:
    src=path_from_config(load_config(),key);dst=Path(tmp)/key
    shutil.copytree(src,dst);c['paths'][key]=str(dst)
   result=monitor_model(c,simulate_drift=True)
   self.assertTrue(result['drift_alert']);self.assertTrue(result['quality_alert'])
