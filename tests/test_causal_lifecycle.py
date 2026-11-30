import unittest,tempfile,copy,shutil,json
from pathlib import Path
import numpy as np
import pandas as pd
from micromobility.common import load_config,path_from_config
from micromobility.features import load_panel,transform_panel
from micromobility.lifecycle import forecast_next,retrain,rollback,active

class CausalTests(unittest.TestCase):
 def test_future_values_cannot_change_past_features(self):
  c=load_config();panel=load_panel(c);cut=pd.Timestamp('2025-06-01')
  before=transform_panel(panel);changed=panel.copy()
  numeric=changed.select_dtypes('number').columns
  changed.loc[changed.date>=cut,numeric]=999999
  after=transform_panel(changed)
  cols=[x for x in before if x!='trips']
  pd.testing.assert_frame_equal(before.loc[before.date<=str(cut.date()),cols].reset_index(drop=True),after.loc[after.date<=str(cut.date()),cols].reset_index(drop=True))
 def test_prefix_matches_full_history(self):
  panel=load_panel(load_config());cut=pd.Timestamp('2025-06-01')
  prefix=transform_panel(panel[panel.date<=cut]);full=transform_panel(panel)
  pd.testing.assert_frame_equal(prefix.reset_index(drop=True),full[full.date<=str(cut.date())].reset_index(drop=True))
 def test_forecast_and_retraining_and_rollback(self):
  c=load_config()
  with tempfile.TemporaryDirectory() as tmp:
   c=copy.deepcopy(c)
   for key in c['paths']:
    source=path_from_config(load_config(),key);dest=Path(tmp)/key
    shutil.copytree(source,dest);c['paths'][key]=str(dest)
   a=path_from_config(c,'artifacts');reg=json.loads((a/'model_registry.json').read_text())
   initial=next(v for v in reversed(reg['versions']) if v.get('metadata_artifact') and not v['version'].startswith('retrain-'))
   reg['active_version']=initial['version'];initial['status']='production'
   (a/'model_registry.json').write_text(json.dumps(reg))
   original=active(c)[1]['version'];first=forecast_next(c)
   panel=load_panel(c)
   self.assertEqual(first[0]['date'],str((panel.date.max()+pd.Timedelta(days=1)).date()))
   self.assertEqual(len(first),5);self.assertTrue(all(x['forecast']>=0 for x in first))
   result=retrain(c,force=True)
   self.assertLess(result['candidate_trained_through'],result['gate_start'])
   self.assertLess(result['incumbent_trained_through'],result['gate_start'])
   if result['status']=='promoted':
    self.assertNotEqual(active(c)[1]['version'],original)
    self.assertEqual(rollback(c)['active_version'],original)
    self.assertEqual(forecast_next(c),first)
   else:self.assertEqual(active(c)[1]['version'],original)
