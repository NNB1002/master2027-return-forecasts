# Input contract for authorized replication

The public verifier requires no additional files. Full estimation and resampling need the original archive snapshots below. Files are matched by their suffix inside each ZIP. Only the headers are reproduced here. The archives also contain other material that the two analysis stages do not read.

Use an isolated local copy for a rerun. Keep the archives and the resulting observation-level files out of version control. Compare the archive hashes to phase2/results/audit.json before starting. Series must be aligned and adjusted as described in Section III of the paper. A current download can have different vintages. The retained histories and archived forecasts cannot be reconstructed uniquely from these column names.

## MASTER2027_Analysis_and_Figure_Data_20261109.zip

### input/model_ready_h1.csv

```csv
ticker,date,target_date,y,ret_t,ret_lag1,ret_lag2,ret_cum5,ret_cum10,ret_cum20,vol5,vol20,volume_dlog,volume_ratio20,ma_ratio_5,ma_ratio_20,rsi_14,macd_pct,macd_signal_pct,macd_hist_pct,vnindex,brent_lag1,usdvnd_lag1,brent_info_dlog,brent_info_dlog_lag1,brent_info_cum5,brent_info_sd20,fx_info_dlog,fx_info_dlog_lag1,fx_info_cum5,fx_info_sd20,vnindex_info_dlog,vnindex_info_dlog_lag1,vnindex_info_cum5,vnindex_info_sd20
```

### input/model_ready_h5.csv

```csv
ticker,date,target_date,y,ret_t,ret_lag1,ret_lag2,ret_cum5,ret_cum10,ret_cum20,vol5,vol20,volume_dlog,volume_ratio20,ma_ratio_5,ma_ratio_20,rsi_14,macd_pct,macd_signal_pct,macd_hist_pct,vnindex,brent_lag1,usdvnd_lag1,brent_info_dlog,brent_info_dlog_lag1,brent_info_cum5,brent_info_sd20,fx_info_dlog,fx_info_dlog_lag1,fx_info_cum5,fx_info_sd20,vnindex_info_dlog,vnindex_info_dlog_lag1,vnindex_info_cum5,vnindex_info_sd20
```

### input/model_ready_h20.csv

```csv
ticker,date,target_date,y,ret_t,ret_lag1,ret_lag2,ret_cum5,ret_cum10,ret_cum20,vol5,vol20,volume_dlog,volume_ratio20,ma_ratio_5,ma_ratio_20,rsi_14,macd_pct,macd_signal_pct,macd_hist_pct,vnindex,brent_lag1,usdvnd_lag1,brent_info_dlog,brent_info_dlog_lag1,brent_info_cum5,brent_info_sd20,fx_info_dlog,fx_info_dlog_lag1,fx_info_cum5,fx_info_sd20,vnindex_info_dlog,vnindex_info_dlog_lag1,vnindex_info_cum5,vnindex_info_sd20
```

### results/predictions_8_models.csv

```csv
observation_id,date,target_date,ticker,horizon,fold,actual,model,predicted
```

### input/outer_split_audit.csv

```csv
train_first,train_last,train_target_last,test_first,test_last,cutoff,n_train,n_test,n_purged,ticker,horizon,fold,feature_set
```

## MASTER2027_Sensitivity_Audit.zip

### run/sensitivity_predictions.csv

```csv
observation_id,date,target_date,ticker,horizon,fold,actual,predicted,model
```

### run/pooled_rmse.csv

```csv
ticker,horizon,model,n,rmse,r2_vs_zero,r2_vs_mean
```

### run/selected_parameters.csv

```csv
model,ticker,horizon,fold,depth,eta,min_child_weight,rounds,inner_rmse
```
