from __future__ import annotations
import numpy as np
import pandas as pd
from .common import load_config,path_from_config,ensure_dirs,write_json,stable_hash
HOLIDAYS={'01-01','01-02','01-07','02-23','03-08','05-01','05-09','06-12','11-04'}

def parse_event_logs(path):
    columns=['date','district','event_count','incident_count','closure_count','event_impact']
    if not path.exists(): return pd.DataFrame(columns=columns)
    rows=pd.read_csv(path)
    if rows.empty:return pd.DataFrame(columns=columns)
    rows['date']=pd.to_datetime(rows.timestamp).dt.normalize()
    text=rows.text.fillna('').str.lower()
    rows['incident']=text.str.contains('инцидент|авари|техническ',regex=True).astype(int)
    rows['closure']=text.str.contains('закрыт',regex=True).astype(int)
    rows['event_impact']=np.where(rows.incident.eq(1),-.15,.18)
    return rows.groupby(['date','district'],as_index=False).agg(event_count=('event_id','count'),incident_count=('incident','sum'),closure_count=('closure','sum'),event_impact=('event_impact','sum'))

def load_panel(config):
    raw=path_from_config(config,'raw')
    trips=pd.read_csv(raw/'trips.csv');weather=pd.read_csv(raw/'weather.csv');status=pd.read_csv(raw/'station_status.csv')
    for frame in (trips,weather,status):frame['date']=pd.to_datetime(frame.date).dt.normalize()
    events=parse_event_logs(raw/'event_logs.csv')
    panel=trips.merge(weather,on='date',how='left',validate='many_to_one').merge(status,on=['date','district'],how='left',validate='one_to_one').merge(events,on=['date','district'],how='left',validate='one_to_one')
    return panel

def transform_panel(panel):
    """At day D only calendar D and observations up to D-1 are available.
    No fitting, interpolation from the future, target clipping, or global statistics.
    Missing labels remain missing and never enter scoring as imputed facts.
    """
    panel=panel.copy();panel['date']=pd.to_datetime(panel.date)
    districts=sorted(panel.district.unique()); dates=pd.date_range(panel.date.min(),panel.date.max())
    idx=pd.MultiIndex.from_product([districts,dates],names=['district','date'])
    table=panel.set_index(['district','date']).reindex(idx).reset_index().sort_values(['district','date'])
    table['trips']=pd.to_numeric(table.trips,errors='coerce').where(lambda x:x>=0)
    history=table.groupby('district').trips.ffill()
    table['trips_lag_1']=history.groupby(table.district).shift(1)
    for lag in (7,14):table[f'trips_lag_{lag}']=history.groupby(table.district).shift(lag)
    for window in (7,28):
        shifted=table.trips_lag_1
        table[f'trips_roll_mean_{window}']=shifted.groupby(table.district).transform(lambda x:x.rolling(window,min_periods=window).mean())
    table['trips_roll_std_7']=table.trips_lag_1.groupby(table.district).transform(lambda x:x.rolling(7,min_periods=7).std())
    exogenous=['temp_c','rain_mm','wind_kmh','available_bikes','closed_stations','station_count','event_count','incident_count','closure_count','event_impact']
    for col in exogenous:
        values=pd.to_numeric(table[col],errors='coerce')
        if col in ['event_count','incident_count','closure_count','event_impact']:values=values.fillna(0)
        if col not in ['temp_c','event_impact']:values=values.where(values>=0)
        table[col+'_prev_day']=values.groupby(table.district).ffill().groupby(table.district).shift(1)
    table=table.drop(columns=exogenous+['source'],errors='ignore')
    table['dow']=table.date.dt.dayofweek;table['month']=table.date.dt.month;table['day_of_year']=table.date.dt.dayofyear
    table['is_weekend']=(table.dow>=5).astype(int);table['is_holiday']=table.date.dt.strftime('%m-%d').isin(HOLIDAYS).astype(int)
    table=table.dropna(subset=['trips_lag_14','trips_roll_mean_28'])
    table['date']=table.date.dt.strftime('%Y-%m-%d')
    return table.sort_values(['date','district']).reset_index(drop=True)

def build_features(config=None):
    config=config or load_config();ensure_dirs(config)
    panel=load_panel(config);table=transform_panel(panel).dropna(subset=['trips']).reset_index(drop=True)
    processed=path_from_config(config,'processed');table.to_csv(processed/'features.csv',index=False)
    version=stable_hash(table.to_dict('records'))
    numeric=[c for c in table if c not in ['date','district','trips'] and pd.api.types.is_numeric_dtype(table[c])]
    write_json(processed/'feature_metadata.json',{'numeric':numeric,'categorical':['district'],'target':'trips','data_version':version,'leakage_guard':'Only previous-day observations and current calendar. No future interpolation or target clipping.'})
    write_json(processed/'quality_report.json',{'rows_input':len(panel),'rows_output':len(table),'missing_targets_excluded':int(panel.trips.isna().sum()),'data_version':version,'feature_count':len(table.columns),'date_min':table.date.min(),'date_max':table.date.max()})
    return table
