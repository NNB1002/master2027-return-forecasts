# Analysis code

This page mirrors the Python files from the [replication archive](MASTER2027_GitHub.zip) for reading on GitHub. Extract the archive to run the scripts with their original directory structure.

## annual/code/diagnostics_and_figure_data.py

```python
"""Compute conditional uncertainty and export plotting data; creates no images."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd

MAIN_CURVES = ['DynReg-ARMA', 'Ridge', 'XGBoost']
CONTRASTS = [(x,'Zero') for x in ['HistoricalMean','AR1','RWDrift','Ridge','Lasso','DynReg-ARMA','XGBoost']] + [('XGBoost','Ridge')]


def circular_sums(values, length):
    n=len(values)
    extended=np.vstack([values,values[:length-1]]) if length>1 else values
    cs=np.vstack([np.zeros((1,values.shape[1])),np.cumsum(extended,axis=0)])
    return cs[np.arange(n)+length]-cs[np.arange(n)]


def resample_means(parts, length, B, rng):
    q=parts[0].shape[1]
    draws=np.zeros((B,q))
    total_n=sum(len(x) for x in parts)
    for d in parts:
        n=len(d)
        complete, rem=divmod(n,length)
        starts=rng.integers(0,n,size=(B,complete+bool(rem)))
        if complete:
            draws+=circular_sums(d,length)[starts[:,:complete]].sum(axis=1)
        if rem:
            draws+=circular_sums(d,rem)[starts[:,-1]]
    return draws/total_n


def main(args):
    root=Path(args.root)
    res=root/'results';fig=root/'figure_data'
    fig.mkdir(exist_ok=True)
    p=pd.read_csv(res/'predictions_8_models.csv',parse_dates=['date','target_date'])
    keys=['ticker','horizon','fold','date','target_date','observation_id']
    actual=p.pivot(index=keys,columns='model',values='actual')
    assert actual.shape==(14871,8)
    assert np.allclose(actual.to_numpy(),actual['Zero'].to_numpy()[:,None],rtol=0,atol=1e-13)
    wide=p.pivot(index=keys,columns='model',values='predicted').reset_index()
    wide['actual']=actual['Zero'].to_numpy()
    rng=np.random.default_rng(20261108)
    B=10000
    intervals=[]
    for (tk,h),g in wide.groupby(['ticker','horizon'],sort=True):
        g=g.sort_values('date')
        y=g.actual.to_numpy()
        errors={name:(y-g[name].to_numpy())**2 for name in actual.columns}
        delta=np.column_stack([errors[a]-errors[b] for a,b in CONTRASTS])
        years=g.fold.to_numpy()
        parts=[delta[years==yr] for yr in sorted(np.unique(years))]
        # The block-sum implementation is checked against literal index expansion.
        test_rng=np.random.default_rng(12)
        ex=parts[0];L=40;n=len(ex);k=(n+L-1)//L
        starts=test_rng.integers(0,n,size=(11,k))
        expanded=((starts[:,:,None]+np.arange(L))%n).reshape(11,-1)[:,:n]
        literal=ex[expanded].sum(axis=1)
        full,rem=divmod(n,L)
        compact=circular_sums(ex,L)[starts[:,:full]].sum(axis=1)
        if rem:compact+=circular_sums(ex,rem)[starts[:,-1]]
        assert np.allclose(literal,compact,atol=1e-13,rtol=1e-12)
        for L in [5,10,20,40,60]:
            draws=resample_means(parts,L,B,rng)
            bounds=np.quantile(draws,[.025,.975,.05/(2*9),1-.05/(2*9)],axis=0,method='linear')
            for j,(a,b) in enumerate(CONTRASTS):
                intervals.append(dict(ticker=tk,horizon=int(h),model=a,reference=b,block_length=L,
                                      n=len(g),mean_loss_difference=float(delta[:,j].mean()),
                                      lower95=float(bounds[0,j]),upper95=float(bounds[1,j]),
                                      lower_bonf9=float(bounds[2,j]),upper_bonf9=float(bounds[3,j]),B=B,seed=20261108))
        print(f'Bootstrap completed {tk} h={h}',flush=True)
    ci=pd.DataFrame(intervals)
    ci.to_csv(res/'bootstrap_intervals.csv',index=False)
    envelope=ci.groupby(['ticker','horizon','model','reference'],sort=True).agg(
        mean_loss_difference=('mean_loss_difference','first'),
        minimum_lower95=('lower95','min'),maximum_upper95=('upper95','max'),
        positive_lengths=('lower95',lambda x:int((x>0).sum())),
        negative_lengths=('upper95',lambda x:int((x<0).sum())))
    envelope.to_csv(res/'bootstrap_envelopes.csv')
    ci.query('block_length == 40 and model == "XGBoost" and reference == "Ridge"').to_csv(
        res/'xgb_minus_ridge_primary_intervals.csv',index=False)

    # Descriptives describe target values on the shared test origins; not independent replicates.
    desc=[]
    for (tk,h),g in wide.groupby(['ticker','horizon'],sort=True):
        y=g.actual.to_numpy()
        desc.append(dict(ticker=tk,horizon=int(h),n=len(y),first_origin=str(g.date.min().date()),
                         last_origin=str(g.date.max().date()),last_target=str(g.target_date.max().date()),
                         mean=float(y.mean()),sd=float(y.std(ddof=1)),median=float(np.median(y)),
                         q05=float(np.quantile(y,.05)),q95=float(np.quantile(y,.95)),
                         minimum=float(y.min()),maximum=float(y.max()),zero_return_share=float(np.mean(y==0))))
    pd.DataFrame(desc).to_csv(res/'test_target_descriptives.csv',index=False)

    csed_rows=[]
    endpoint_rows=[]
    main_rows=[]
    pooled=pd.read_csv(res/'pooled_metrics.csv').set_index(['ticker','horizon','model'])
    for (tk,h),g in wide.groupby(['ticker','horizon'],sort=True):
        g=g.sort_values('date').reset_index(drop=True)
        y=g.actual.to_numpy()
        e0=y*y
        denom=e0.sum()
        one=g[keys+['actual']].copy()
        one['zero_total_sse']=denom
        for model in actual.columns:
            em=(y-g[model].to_numpy())**2
            raw=np.cumsum(e0-em)
            normalized=raw/denom
            assert np.isclose(normalized[-1],pooled.loc[(tk,h,model),'r2zero'],atol=1e-12,rtol=0)
            row=g[keys].copy()
            row['model']=model
            row['zero_squared_error']=e0
            row['model_squared_error']=em
            row['cumulative_zero_minus_model_sse']=raw
            row['normalized_csed']=normalized
            row['zero_total_sse']=denom
            csed_rows.append(row)
            endpoint_rows.append(dict(ticker=tk,horizon=int(h),model=model,last_date=str(g.date.iloc[-1].date()),
                                      last_target=str(g.target_date.iloc[-1].date()),n=len(g),
                                      normalized_csed_endpoint=float(normalized[-1]),r2zero=float(pooled.loc[(tk,h,model),'r2zero']),
                                      csed_min=float(normalized.min()),csed_min_date=str(g.date.iloc[int(np.argmin(normalized))].date()),
                                      csed_max=float(normalized.max()),csed_max_date=str(g.date.iloc[int(np.argmax(normalized))].date())))
            if model in MAIN_CURVES:
                one['csed_'+model.replace('-','_')]=normalized
        main_rows.append(one)
    pd.concat(csed_rows,ignore_index=True).to_csv(fig/'CSED_all_methods_long.csv',index=False,date_format='%Y-%m-%d')
    main_wide=pd.concat(main_rows,ignore_index=True)
    main_wide.to_csv(fig/'CSED_main_wide.csv',index=False,date_format='%Y-%m-%d')
    axes=[]
    for h,g in main_wide.groupby('horizon'):
        values=g[['csed_DynReg_ARMA','csed_Ridge','csed_XGBoost']].to_numpy()
        lo=min(float(values.min()),0);hi=max(float(values.max()),0);pad=.05*(hi-lo)
        axes.append(dict(horizon=int(h),y_min_data=lo,y_max_data=hi,y_min_suggested=lo-pad,y_max_suggested=hi+pad))
    pd.DataFrame(axes).to_csv(fig/'CSED_axis_ranges.csv',index=False)
    pd.DataFrame(endpoint_rows).to_csv(fig/'CSED_endpoints_check.csv',index=False)

    # Optional error-distribution figure: every out-of-sample absolute error is retained.
    ecdf=[]
    for (tk,h,model),g in p.groupby(['ticker','horizon','model'],sort=True):
        error=np.sort(np.abs(g.actual.to_numpy()-g.predicted.to_numpy()))
        scale=pooled.loc[(tk,h,'Zero'),'rmse']
        ecdf.append(pd.DataFrame(dict(ticker=tk,horizon=h,model=model,absolute_error=error,
                                     scaled_absolute_error=error/scale,ecdf=np.arange(1,len(error)+1)/len(error))))
    pd.concat(ecdf,ignore_index=True).to_csv(fig/'error_ECDF_all_methods.csv',index=False)

    outer=pd.read_csv(res/'outer_split_audit.csv')
    outer.to_csv(fig/'timeline_all_outer_folds.csv',index=False)
    outer.query('ticker == "PVD" and horizon == 20 and fold == 2020').to_csv(fig/'timeline_example_PVD_h20_2020.csv',index=False)
    pd.read_csv(res/'inner_split_audit.csv').query('ticker == "PVD" and horizon == 20 and fold == 2020').to_csv(
        fig/'timeline_example_inner_validation.csv',index=False)

    table=[]
    for (tk,h),g in pooled.reset_index().groupby(['ticker','horizon']):
        z=g.set_index('model')
        best=z.rmse.idxmin()
        gain=100*(1-z.loc[best,'rmse']/z.loc['Zero','rmse'])
        table.append(dict(ticker=tk,horizon=int(h),best_method=best,best_rmse=float(z.loc[best,'rmse']),
                          zero_rmse=float(z.loc['Zero','rmse']),rmse_reduction_percent=float(gain)))
    pd.DataFrame(table).to_csv(res/'pooled_winners_all.csv',index=False)
    mean_diff=pd.read_csv(res/'mean_drift_equivalence.csv')
    assert mean_diff.query('horizon == 1').max_prediction_difference_mean_vs_drift.max()<1e-15
    summary=dict(
        B=B,seed=20261108,primary_block_length=40,contrasts=CONTRASTS,
        images_created=0,main_CSED_methods=MAIN_CURVES,
        CSED_definition='cumulative(Zero squared error - Model squared error) / full-test Zero SSE within ticker/horizon',
        CSED_positive_meaning='Model improves on zero cumulatively',
        CSED_denominator='Fixed full-test normalization for retrospective display only; never a predictor or tuning input.',
        endpoint_identity='Final normalized CSED = pooled R2 relative to zero in that same cell.',
        independent_draws='Within-year circular blocks for each ticker/horizon; shared starts across contrasts within a cell. No cross-year resampling or refitting.',
        primary_family='Nine XGBoost-minus-Ridge cells, L=40; Bonferroni two-sided family coverage nominal 95%, percentile tails .05/(2*9). Other reported bounds are pointwise diagnostics.',
        input_predictions_sha256=hashlib.sha256((res/'predictions_8_models.csv').read_bytes()).hexdigest(),
        block_sum_implementation_checked_against_literal_resampling=True,
        mean_equals_drift_at_h1=True,
    )
    (res/'diagnostic_metadata.json').write_text(json.dumps(summary,indent=2))
    print('\nPrimary paired intervals (XGB minus Ridge, units 1e-4):')
    cols=['mean_loss_difference','lower95','upper95','lower_bonf9','upper_bonf9']
    a=ci.query('block_length == 40 and model == "XGBoost" and reference == "Ridge"').copy()
    a[cols]=a[cols]*1e4
    print(a[['ticker','horizon']+cols].to_string(index=False))
    print('\nPooled winners:');print(pd.DataFrame(table).to_string(index=False))
    print('\nDiagnostics and figure data exported. No images created.',flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--root',default=str(Path(__file__).resolve().parents[1]))
    main(ap.parse_args())
```

## annual/code/run_benchmarks.py

```python
"""Fit added benchmarks on retained inputs. This script creates no figures.

Run from any directory:
  python code/run_benchmarks.py --input-dir input --output-dir results

The original three forecast series are retained without fitting them again.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
from pathlib import Path
import warnings

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import Lasso, Ridge, lasso_path
from threadpoolctl import threadpool_limits

KEYS = ['ticker', 'horizon', 'fold', 'date', 'target_date', 'observation_id']
ORIGINAL = ['Zero', 'DynReg-ARMA', 'XGBoost']
ADDED = ['HistoricalMean', 'AR1', 'RWDrift', 'Ridge', 'Lasso']
PRIMARY = ['Zero', 'HistoricalMean', 'AR1', 'Ridge', 'DynReg-ARMA', 'XGBoost']
RIDGE_GRID = np.logspace(6, -6, 25)
LASSO_GRID = np.logspace(0, -4, 25)
TRAIN_START = pd.Timestamp('2017-01-01')


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def standardize(X, y):
    mean = X.mean(axis=0)
    scale = X.std(axis=0, ddof=0)
    scale[scale == 0] = 1.
    ym, ys = float(y.mean()), float(y.std(ddof=0))
    if ys <= 0:
        raise ValueError('Constant target in a training fold')
    return np.asfortranarray((X - mean) / scale), (y - ym) / ys, mean, scale, ym, ys


def coefficient_paths(X, y):
    # Ridge minimizes ||z_y - Z b||^2/n + lambda ||b||^2.
    u, s, vt = np.linalg.svd(X, full_matrices=False)
    ridge = vt.T @ ((s[:, None] / (s[:, None] ** 2 + len(y) * RIDGE_GRID)) * (u.T @ y)[:, None])
    gram = np.ascontiguousarray(X.T @ X)
    with warnings.catch_warnings():
        warnings.simplefilter('error', ConvergenceWarning)
        alphas, lasso, gaps, iterations = lasso_path(
            X, y, alphas=LASSO_GRID, precompute=gram,
            Xy=X.T @ y, max_iter=50000, tol=1e-8, return_n_iter=True,
        )
    assert np.allclose(alphas, LASSO_GRID)
    assert max(iterations) < 50000
    return {'Ridge': ridge, 'Lasso': lasso}, {'lasso_max_iter': int(max(iterations)), 'lasso_max_dual_gap': float(max(gaps))}


def inner_splits(train):
    years = sorted(train.date.dt.year.unique())
    for year in years[2:]:
        validation = train.index[train.date.dt.year.eq(year)].to_numpy()
        cutoff = train.loc[validation, 'date'].min()
        raw = train.index[train.date.lt(cutoff)].to_numpy()
        fitting = raw[train.loc[raw, 'target_date'].lt(cutoff).to_numpy()]
        assert len(fitting) and len(validation)
        assert train.loc[fitting, 'target_date'].max() < cutoff
        yield int(year), fitting, validation, len(raw) - len(fitting)


def metrics(frame):
    y, pred = frame.actual.to_numpy(), frame.predicted.to_numpy()
    loss = (y - pred) ** 2
    return dict(n=len(y), rmse=float(np.sqrt(loss.mean())), mae=float(np.abs(y - pred).mean()),
                mse=float(loss.mean()), sse=float(loss.sum()),
                r2zero=float(1 - loss.sum() / np.dot(y, y)),
                da=float(np.mean(np.sign(y) == np.sign(pred))))


def winners(table, grouping, methods):
    rows = []
    for key, group in table[table.model.isin(methods)].groupby(grouping, sort=True):
        best = group.rmse.min()
        co = group[np.isclose(group.rmse, best, rtol=1e-12, atol=0)].model.tolist()
        rows.append(dict(zip(grouping, key if isinstance(key, tuple) else (key,))) |
                    dict(winners=';'.join(sorted(co)), n_co_winners=len(co), minimum_rmse=float(best)))
    return pd.DataFrame(rows)


def main(args):
    inp, out = Path(args.input_dir), Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / 'model_parameters').mkdir(exist_ok=True)
    datasets = {}
    hashes = {}
    for h in (1, 5, 20):
        path = inp / f'model_ready_h{h}.csv'
        hashes[path.name] = digest(path)
        d = pd.read_csv(path, parse_dates=['date', 'target_date']).sort_values(['ticker', 'date']).reset_index(drop=True)
        assert not d.duplicated(['ticker', 'date']).any() and not d.isna().any().any()
        assert d.target_date.gt(d.date).all()
        datasets[h] = d
    features = [c for c in datasets[1] if c not in ['ticker', 'date', 'target_date', 'y']]
    assert len(features) == 31
    for d in datasets.values():
        assert features == [c for c in d if c not in ['ticker', 'date', 'target_date', 'y']]

    original_path = inp / 'predictions_3_models.csv'
    hashes[original_path.name] = digest(original_path)
    old = pd.read_csv(original_path, parse_dates=['date', 'target_date'])
    assert set(old.model) == set(ORIGINAL)
    assert not old.duplicated(KEYS + ['model']).any()
    zero = old[old.model.eq('Zero')].copy()
    assert len(zero) == 14871 and np.all(zero.predicted == 0)
    zero = zero.sort_values(KEYS)
    protocol = dict(
        written_before_added_model_fits_utc=datetime.now(timezone.utc).isoformat(),
        context='Benchmark extension of an already inspected test sample; not a preregistered study.',
        input_sha256=hashes, features=features, train_start='2017-01-01', test_years=list(range(2020, 2027)),
        outer_training='origin >= 2017-01-01 and origin < cutoff and target_date < cutoff',
        inner_validation='Exact ordered outer-training subset; successive validation years from its third observed year; inner labels purged before earliest validation origin.',
        tuning_score='Pooled validation squared errors, equal weight per observation; strongest penalty breaks numerical ties (rtol=1e-12).',
        ridge_lambda=RIDGE_GRID.tolist(), ridge_objective='mean((z_y-Zb)^2)+lambda*sum(b^2); sklearn alpha=n_train*lambda',
        lasso_lambda=LASSO_GRID.tolist(), lasso_objective='mean((z_y-Zb)^2)/2+lambda*sum(abs(b))',
        scaling='Means and population SD of X and y learned separately within every fit, including inner folds; unpenalized intercept.',
        lasso_tolerance=1e-8, lasso_max_iterations=50000,
        historical_mean='Mean of observable forward h-session targets at each annual cutoff; frozen during the year.',
        drift='h times mean observable one-session targets at the same annual cutoff; frozen during the year.',
        ar1='OLS y_(t,1)=c+phi*r_t on observable one-session training labels. At each test origin start from observed r_t and sum h recursive return forecasts. Annual coefficients fixed.',
        original_forecasts='Unchanged; no refit of DynReg-ARMA or XGBoost.',
        primary_methods=PRIMARY, additional_sensitivity_methods=['RWDrift', 'Lasso'],
        bootstrap_plan=dict(B=10000, seed=20261108, block_lengths=[5,10,20,40,60], primary_length=40,
                            comparisons='Each nonzero model minus zero; XGBoost minus Ridge.',
                            multiplicity='Pointwise 95% diagnostics; Bonferroni 95% family intervals for nine XGBoost-minus-Ridge cells at L=40.'),
        figures='No image files generated. Main CSED data: DynReg-ARMA, Ridge, XGBoost versus zero, fixed before added-model fitting.',
        versions={x: importlib.metadata.version(x) for x in ['numpy', 'pandas', 'scikit-learn', 'scipy']},
    )
    (out / 'extension_protocol.json').write_text(json.dumps(protocol, indent=2))

    stored_outer = pd.read_csv(inp / 'outer_split_audit.csv')
    stored_inner = pd.read_csv(inp / 'inner_split_audit.csv')
    added_predictions, outer_log, inner_log, cv_rows, chosen, coefficient_rows, ar_log, equivalence = [], [], [], [], [], [], [], []
    validation_errors = []
    ar_fits = {}
    for tk in sorted(zero.ticker.unique()):
        one = datasets[1].query('ticker == @tk').sort_values('date').reset_index(drop=True)
        assert np.allclose(one.y.iloc[:-1], one.ret_t.iloc[1:], rtol=0, atol=1e-12)
        for year in range(2020, 2027):
            cutoff = pd.Timestamp(f'{year}-01-01')
            tr = one[one.date.ge(TRAIN_START) & one.date.lt(cutoff) & one.target_date.lt(cutoff)]
            design = np.column_stack([np.ones(len(tr)), tr.ret_t.to_numpy()])
            beta = np.linalg.lstsq(design, tr.y.to_numpy(), rcond=None)[0]
            drift = float(tr.y.mean())
            ar_fits[tk, year] = (beta, drift)
            ar_log.append(dict(ticker=tk, year=year, n=len(tr), c=beta[0], phi=beta[1], mean_one_session_return=drift,
                               train_first=str(tr.date.min().date()), train_last=str(tr.date.max().date()),
                               train_target_last=str(tr.target_date.max().date())))

    for (tk, h, year), base in zero.groupby(['ticker', 'horizon', 'fold'], sort=True):
        tk, h, year = str(tk), int(h), int(year)
        cutoff = pd.Timestamp(f'{year}-01-01')
        part = datasets[h].query('ticker == @tk').sort_values('date').reset_index(drop=True)
        raw = part[part.date.ge(TRAIN_START) & part.date.lt(cutoff)]
        train = raw[raw.target_date.lt(cutoff)].reset_index(drop=True)
        test = base.drop(columns=['predicted', 'model']).merge(part, on=['ticker', 'date', 'target_date'], validate='one_to_one')
        test = test.sort_values('date').reset_index(drop=True)
        assert len(test) == len(base) and np.allclose(test.actual, test.y, atol=1e-13, rtol=0)
        assert train.target_date.max() < test.date.min()
        previous = stored_outer.query('ticker == @tk and horizon == @h and fold == @year and feature_set == "With_Brent"').iloc[0]
        assert len(train) == int(previous.n_train) and len(test) == int(previous.n_test)
        assert str(train.date.max().date()) == previous.train_last
        assert str(train.target_date.max().date()) == previous.train_target_last
        outer_log.append(dict(ticker=tk, horizon=h, fold=year, cutoff=str(cutoff.date()), n_train=len(train), n_test=len(test),
                              n_purged=len(raw)-len(train), train_first=str(train.date.min().date()), train_last=str(train.date.max().date()),
                              train_target_last=str(train.target_date.max().date()), test_first=str(test.date.min().date()),
                              test_last=str(test.date.max().date()), test_target_last=str(test.target_date.max().date())))
        X, y = train[features].to_numpy(), train.y.to_numpy()
        pooled = {name: np.zeros(25) for name in ['Ridge', 'Lasso']}
        n_validation = 0
        split_count = 0
        for valid_year, fit_i, valid_i, purged in inner_splits(train):
            split_count += 1
            Xs, ys, xm, xs, ym, ysd = standardize(X[fit_i], y[fit_i])
            paths, diagnostics = coefficient_paths(Xs, ys)
            xv = (X[valid_i] - xm) / xs
            n_validation += len(valid_i)
            reference = stored_inner.query('ticker == @tk and horizon == @h and fold == @year and validation_year == @valid_year and feature_set == "With_Brent"').iloc[0]
            assert int(reference.n_train) == len(fit_i) and int(reference.n_validation) == len(valid_i)
            assert str(train.loc[fit_i, 'target_date'].max().date()) == reference.train_target_last
            inner_log.append(dict(ticker=tk, horizon=h, fold=year, validation_year=valid_year, n_train=len(fit_i), n_validation=len(valid_i),
                                  n_purged=purged, train_target_last=str(train.loc[fit_i, 'target_date'].max().date()),
                                  validation_first=str(train.loc[valid_i, 'date'].min().date()),
                                  validation_last=str(train.loc[valid_i, 'date'].max().date()), **diagnostics))
            for name, coef in paths.items():
                pred = ym + ysd * (xv @ coef)
                pooled[name] += np.sum((y[valid_i, None] - pred) ** 2, axis=0)

        Xs, ys, xm, xs, ym, ysd = standardize(X, y)
        paths, final_diagnostics = coefficient_paths(Xs, ys)
        xt = (test[features].to_numpy() - xm) / xs
        pred = {'HistoricalMean': np.full(len(test), ym)}
        beta, drift = ar_fits[tk, year]
        state = test.ret_t.to_numpy().copy()
        cumulative = np.zeros(len(test))
        for step in range(h):
            state = beta[0] + beta[1] * state
            cumulative += state
        pred['AR1'] = cumulative
        pred['RWDrift'] = np.full(len(test), h * drift)
        equivalence.append(dict(ticker=tk, horizon=h, fold=year, max_prediction_difference_mean_vs_drift=float(abs(ym-h*drift))))
        for name, grid in [('Ridge', RIDGE_GRID), ('Lasso', LASSO_GRID)]:
            scores = np.sqrt(pooled[name] / n_validation)
            best = int(np.flatnonzero(np.isclose(scores, scores.min(), rtol=1e-12, atol=0))[0])
            coef = paths[name][:, best]
            pred[name] = ym + ysd * (xt @ coef)
            raw_coef = ysd * coef / xs
            intercept = ym - raw_coef @ xm
            chosen.append(dict(ticker=tk, horizon=h, fold=year, model=name, lambda_value=float(grid[best]),
                               pooled_validation_rmse=float(scores[best]), n_inner_folds=split_count,
                               selected_index=best, n_nonzero=int(np.count_nonzero(np.abs(coef)>1e-12)),
                               intercept_raw=float(intercept), **final_diagnostics))
            for lam, score in zip(grid, scores):
                cv_rows.append(dict(ticker=tk, horizon=h, fold=year, model=name, lambda_value=float(lam),
                                    pooled_validation_rmse=float(score), n_validation=n_validation, n_inner_folds=split_count))
            for feature, b in zip(features, raw_coef):
                coefficient_rows.append(dict(ticker=tk, horizon=h, fold=year, model=name, feature=feature, coefficient_raw=float(b)))
            np.savez_compressed(out/'model_parameters'/f'{tk}_h{h}_{year}_{name}.npz', features=np.array(features),
                                x_mean=xm, x_scale=xs, y_mean=ym, y_scale=ysd, coefficient_standardized=coef,
                                coefficient_raw=raw_coef, intercept_raw=intercept, lambda_value=grid[best])
            # Independent estimator checks in one held-out outer fold per horizon.
            if tk == 'GAS' and year == 2020:
                if name == 'Ridge':
                    ref = Ridge(alpha=len(y)*grid[best], fit_intercept=False, solver='svd').fit(Xs, ys)
                else:
                    ref = Lasso(alpha=grid[best], fit_intercept=False, max_iter=100000, tol=1e-10).fit(Xs, ys)
                delta = float(np.max(np.abs(pred[name] - (ym+ysd*ref.predict(xt)))))
                assert delta < 2e-6, (name, h, delta)
                validation_errors.append(dict(model=name, horizon=h, maximum_absolute_prediction_difference=delta))
        for name in ADDED:
            values = pred[name]
            assert len(values) == len(test) and np.isfinite(values).all()
            frame = test[KEYS+['actual']].copy()
            frame['model'], frame['predicted'] = name, values
            added_predictions.append(frame)
        print(f'Completed {tk} h={h} {year}: {len(train)} train, {len(test)} test, {split_count} inner folds', flush=True)

    new = pd.concat(added_predictions, ignore_index=True)
    full = pd.concat([old, new], ignore_index=True).sort_values(KEYS+['model']).reset_index(drop=True)
    assert len(full) == 14871*8 and not full.duplicated(KEYS+['model']).any()
    assert full.groupby('model').size().eq(14871).all()
    full.to_csv(out/'predictions_8_models.csv', index=False, date_format='%Y-%m-%d')
    for name, rows in [('outer_split_audit', outer_log), ('inner_split_audit', inner_log), ('tuning_scores', cv_rows),
                       ('selected_parameters', chosen), ('coefficients', coefficient_rows), ('ar1_drift_parameters', ar_log),
                       ('mean_drift_equivalence', equivalence), ('estimator_crosschecks', validation_errors)]:
        pd.DataFrame(rows).to_csv(out/f'{name}.csv', index=False)
    pooled_rows, annual_rows, loo_rows = [], [], []
    for (tk,h,name), g in full.groupby(['ticker','horizon','model'], sort=True):
        pooled_rows.append(dict(ticker=tk,horizon=h,model=name,**metrics(g)))
        for year, a in g.groupby('fold'):
            annual_rows.append(dict(ticker=tk,horizon=h,year=int(year),model=name,**metrics(a)))
            loo_rows.append(dict(ticker=tk,horizon=h,deleted_year=int(year),model=name,**metrics(g[g.fold.ne(year)])))
    pooled, annual, loo = map(pd.DataFrame, [pooled_rows,annual_rows,loo_rows])
    for filename, frame in [('pooled_metrics',pooled),('annual_metrics',annual),('loo_metrics',loo)]:
        frame.to_csv(out/f'{filename}.csv',index=False)
    for name, methods in [('primary',PRIMARY),('all',ORIGINAL+ADDED),('original',ORIGINAL)]:
        winners(annual,['ticker','horizon','year'],methods).to_csv(out/f'annual_winners_{name}.csv',index=False)
        winners(loo,['ticker','horizon','deleted_year'],methods).to_csv(out/f'loo_winners_{name}.csv',index=False)
    summary = dict(input_hashes=hashes, paired_rows=14871, predictions=len(full), methods=ORIGINAL+ADDED,
                   old_forecasts_unchanged=True, outer_folds=len(outer_log), inner_folds=len(inner_log),
                   all_targets_match=True, estimator_crosschecks=validation_errors,
                   ar1_phi_min=float(pd.DataFrame(ar_log).phi.min()), ar1_phi_max=float(pd.DataFrame(ar_log).phi.max()))
    (out/'run_summary.json').write_text(json.dumps(summary,indent=2))
    print('\nPooled RMSE:')
    print(pooled.pivot(index=['ticker','horizon'],columns='model',values='rmse').to_string())
    print('\nAll benchmark fits and lineage checks completed.',flush=True)


if __name__ == '__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--input-dir',default=str(Path(__file__).resolve().parents[1]/'input'))
    ap.add_argument('--output-dir',default=str(Path(__file__).resolve().parents[1]/'results'))
    with threadpool_limits(limits=1):
        main(ap.parse_args())
```

## annual/code/sensitivity.py

```python
"""One fixed sensitivity grid, and separate Brent and level-predictor contrasts."""
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
import argparse
import hashlib
import json
import os

import numpy as np
import pandas as pd
import xgboost as xgb


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent / "inputs"
PACKAGE = ROOT / "annual"
XGB = ROOT / "xgboost"
FE = ROOT / "features"
OUT = HERE / "run"
SEED = 2026
LEVELS = ["vnindex", "brent_lag1", "usdvnd_lag1"]
BRENT = ["brent_lag1", "brent_info_dlog", "brent_info_dlog_lag1", "brent_info_cum5", "brent_info_sd20"]
ORIGINAL = tuple((d, eta, w, rounds) for d, eta, w, rounds in product([2, 3, 4], [.03, .10], [1, 5], [100, 300]))
# Retain every original candidate. Add weak candidates without searching on the outer losses.
ADDED = tuple((d, eta, w, rounds) for d, eta, w, rounds in product([1, 2], [.005, .01, .03], [1, 5], [1, 5, 20, 50]))
CONFIG = dict(objective="reg:squarederror", eval_metric="rmse", tree_method="hist",
              seed=SEED, nthread=1, subsample=.8, colsample_bytree=.8, reg_lambda=1, reg_alpha=0)
assert len(ORIGINAL) == 24 and len(ADDED) == 48 and not (set(ORIGINAL) & set(ADDED))


def brent_features(a):
    z = np.log(a / a.shift(1))
    return pd.DataFrame({BRENT[0]: a, BRENT[1]: z, BRENT[2]: z.shift(1),
                         BRENT[3]: np.log(a/a.shift(5)), BRENT[4]: z.rolling(20).std(ddof=1)})


def obs_date_data():
    path = FE / "data/processed"
    dated = pd.read_csv(path / "brent_clean.csv").dropna(subset=["brent"]).sort_values("date")
    tables, changed, total = {}, 0, 0
    for tk in ["GAS", "PVD", "PVS"]:
        stocks = pd.read_csv(path / f"{tk}_macro_merged.csv").sort_values("date")
        assert not stocks.date.duplicated().any()
        observed = pd.merge_asof(stocks[["date"]].assign(date=lambda d: pd.to_datetime(d.date)),
                                 dated.assign(date=lambda d: pd.to_datetime(d.date)),
                                 on="date", direction="backward", allow_exact_matches=False)["brent"]
        assert observed.notna().all()
        n = int(np.sum(observed.to_numpy() != stocks.brent_lag1.to_numpy()))
        changed += n
        total += len(stocks)
        correct = brent_features(stocks.brent_lag1).set_index(stocks.date)
        naive = brent_features(observed).set_index(stocks.date)
        tables[tk] = (correct, naive)
    assert (changed, total) == (7409, 7424)
    return tables


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prepare():
    vintages = obs_date_data()
    out = pd.read_csv(PACKAGE / "input/outer_split_audit.csv").set_index(["ticker","horizon","fold"])
    inner = pd.read_csv(PACKAGE / "input/inner_split_audit.csv").set_index(["ticker","horizon","fold","validation_year"])
    best = pd.read_csv(XGB / "output/xgboost/params/best_params.csv").set_index(["ticker","horizon","fold"])
    old = pd.read_csv(PACKAGE / "results/predictions_8_models.csv").query('model == "XGBoost"')
    cells = []
    for h in [1, 5, 20]:
        path = PACKAGE / f"input/model_ready_h{h}.csv"
        assert sha(path) == sha(XGB / f"data/processed/model_ready_h{h}.csv")
        dataset = pd.read_csv(path)
        features = list(dataset.columns[4:])
        assert len(features) == 31 and set(LEVELS + BRENT).issubset(features)
        for tk, d in dataset.groupby("ticker", sort=True):
            d = d.sort_values("date").reset_index(drop=True)
            d = d.loc[d.date.ge("2017-01-01") & d.date.le("2026-08-31") & d.target_date.le("2026-08-31")].reset_index(drop=True)
            correct, naive = vintages[tk]
            np.testing.assert_allclose(correct.loc[d.date, BRENT].to_numpy(), d[BRENT].to_numpy(), atol=8e-14, rtol=0)
            alt = d.copy()
            alt.loc[:, BRENT] = naive.loc[d.date, BRENT].to_numpy()
            assert np.isfinite(alt[features].to_numpy()).all()
            for year in range(2020,2027):
                co = f"{year}-01-01"
                origin_train = d.date.lt(co).to_numpy()
                train = np.flatnonzero(origin_train & d.target_date.lt(co).to_numpy())
                test = np.flatnonzero(d.date.str.startswith(str(year)))
                oa = out.loc[tk,h,year]
                assert (len(train),len(test),int(origin_train.sum())-len(train)) == tuple(oa[["n_train","n_test","n_purged"]])
                assert tuple(d.loc[train[[0,-1]], "date"]) == (oa.train_first,oa.train_last)
                assert d.loc[train[-1],"target_date"] == oa.train_target_last
                assert tuple(d.loc[test[[0,-1]], "date"]) == (oa.test_first,oa.test_last)
                foldset = []
                for vy in range(2019,year):
                    v = train[d.loc[train,"date"].str.startswith(str(vy)).to_numpy()]
                    v0 = d.loc[v[0],"date"]
                    itr = train[d.loc[train,"target_date"].lt(v0).to_numpy()]
                    ia = inner.loc[tk,h,year,vy]
                    assert (len(itr),len(v),int(d.loc[train,"date"].lt(v0).sum())-len(itr)) == tuple(ia[["n_train","n_validation","n_purged"]])
                    assert (d.loc[itr[0],"date"],d.loc[itr[-1],"date"],d.loc[itr[-1],"target_date"],d.loc[v[0],"date"],d.loc[v[-1],"date"]) == tuple(ia[["train_first","train_last","train_target_last","validation_first","validation_last"]])
                    foldset.append((itr,v))
                orig = old.loc[(old.ticker==tk)&(old.horizon==h)&(old.fold==year)].sort_values("date")
                assert list(d.loc[test,"date"]) == list(orig.date)
                assert list(d.loc[test,"target_date"]) == list(orig.target_date)
                np.testing.assert_allclose(d.loc[test,"y"],orig.actual,atol=2e-14,rtol=0)
                b = best.loc[tk,h,year]
                expected = (int(b.max_depth),float(b.eta),int(b.min_child_weight),int(b.nrounds))
                cells.append((tk,h,year,d,alt,features,train,test,foldset,orig,expected))
    assert len(cells)==63 and sum(len(c[8]) for c in cells)==252 and sum(len(c[7]) for c in cells)==14871
    return cells


def matrix(data, rows, features, y=None):
    return xgb.DMatrix(data.loc[rows,features].to_numpy(),label=y,nthread=1,feature_names=features)


def xparams(depth, eta, weight):
    return CONFIG | dict(max_depth=depth, eta=eta, min_child_weight=weight)


def score_grid(d, features, splits):
    mats = [(matrix(d,t,features,d.loc[t,"y"].to_numpy()),matrix(d,v,features),d.loc[v,"y"].to_numpy()) for t,v in splits]
    paths = {}
    for depth, eta, weight, rounds in ORIGINAL + ADDED:
        paths.setdefault((depth,eta,weight), []).append(rounds)
    scores = {}
    for path, rounds in paths.items():
        sse = dict.fromkeys(rounds,0.)
        for fit, val, actual in mats:
            model = xgb.train(xparams(*path), fit, num_boost_round=max(rounds))
            for k in rounds:
                pred = model.predict(val, iteration_range=(0,k))
                sse[k] += np.square(actual-pred).sum()
        n = sum(len(z) for _,_,z in mats)
        for k in rounds:
            scores[(*path,k)] = float(np.sqrt(sse[k]/n))
    return scores


def choose(scores, keys):
    return min(keys,key=lambda k:(scores[k],k[0],k[3],k[1],k[2]))


def one_cell(args):
    tk,h,year,d,alt,features,train,test,foldset,orig,expected = args
    def predict(frame, cols, key):
        model = xgb.train(xparams(*key[:3]), matrix(frame,train,cols,frame.loc[train,"y"].to_numpy()), num_boost_round=key[3])
        return model.predict(matrix(frame,test,cols))

    full = score_grid(d, features, foldset)
    old = choose(full, ORIGINAL)
    old_fit = predict(d, features, expected)
    full_choice = choose(full, ORIGINAL+ADDED)
    variants = {"Expanded31": (d, features, full, full_choice)}
    for name, frame, cols in [
        ("NoLevels28", d, [f for f in features if f not in LEVELS]),
        ("ObsDate31", alt, features),
    ]:
        scores = score_grid(frame, cols, foldset)
        variants[name] = (frame,cols,scores,choose(scores,ORIGINAL+ADDED))

    records, selections, cv = [], [], []
    for name, (frame,cols,scores,key) in variants.items():
        pred = predict(frame, cols, key)
        rows = orig[["observation_id","date","target_date","ticker","horizon","fold","actual"]].copy()
        rows["predicted"] = pred.astype(float)
        rows["model"] = name
        records.append(rows)
        selections.append(dict(model=name,ticker=tk,horizon=h,fold=year,depth=key[0],eta=key[1],
                               min_child_weight=key[2],rounds=key[3],inner_rmse=scores[key]))
        for (depth,eta,w,r), rmse in scores.items():
            cv.append(dict(model=name,ticker=tk,horizon=h,fold=year,depth=depth,eta=eta,
                           min_child_weight=w,rounds=r,inner_rmse=rmse))

    qa = dict(ticker=tk,horizon=h,fold=year,n_test=len(test),inner_folds=len(foldset),
              old_cv_matches=(old==expected),old_refit_max_abs=float(np.max(np.abs(old_fit-orig.predicted.to_numpy()))),
              new_train_target_last=d.loc[train[-1],"target_date"],cutoff=f"{year}-01-01")
    return pd.concat(records,ignore_index=True),selections,cv,qa


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers",type=int,default=8)
    ap.add_argument("--one",action="store_true")
    args = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    manifest = dict(
        description="Exploratory revision-stage sensitivity on the previously inspected evaluation period",
        old_grid=ORIGINAL, added_candidates=ADDED, shared_parameters=CONFIG, xgboost=xgb.__version__,
        variants={
            "Expanded31": "Original 31 inputs; vintage-based Brent; expanded grid",
            "NoLevels28": "Omit only the three external levels; keep derived changes; vintage-based Brent; same expanded grid",
            "ObsDate31": "Use latest nonmissing published Brent observation strictly before the stock origin by observation date, without vintage release metadata; rebuild the five Brent columns; same expanded grid",
        },
        all_folds="Use the original purged 63 outer splits and 252 chronological inner splits; no tuning on outer targets",
        selection="Pooled inner-validation RMSE; ties: shallower depth, fewer rounds, lower learning rate, lower minimum child weight",
        input_sha256={p.name:sha(p) for p in (PACKAGE/"input").glob("*.csv")},
        brent_calendar_comparison={"changed_stock_date_rows":7409,"stock_date_rows":7424},
    )
    (OUT/"protocol.json").write_text(json.dumps(manifest,indent=2)+"\n")
    cells = prepare()
    if args.one:
        result = one_cell(cells[0])
        print(result[1],result[3],flush=True)
        return
    rows, selections, cv, qa = [],[],[],[]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for i,(a,b,c,d) in enumerate(pool.map(one_cell,cells,chunksize=1),1):
            rows.append(a)
            selections.extend(b)
            cv.extend(c)
            qa.append(d)
            if i % 7 == 0:
                print(f"{i}/63 outer splits complete",flush=True)
    q = pd.DataFrame(qa)
    q.to_csv(OUT/"reproduction_audit.csv",index=False)
    if not q.old_cv_matches.all() or q.old_refit_max_abs.max()>1e-6:
        print("Original grid replay differs",q.query("not old_cv_matches or old_refit_max_abs>0.000001").to_string(index=False),flush=True)
    else:
        print("Original grid replay matches all original selections and forecasts, max difference",q.old_refit_max_abs.max(),flush=True)
    pred = pd.concat(rows,ignore_index=True)
    assert pred.shape[0]==14871*3 and not pred.duplicated(["observation_id","model"]).any()
    pred.to_csv(OUT/"sensitivity_predictions.csv",index=False)
    pd.DataFrame(selections).to_csv(OUT/"selected_parameters.csv",index=False)
    pd.DataFrame(cv).to_csv(OUT/"tuning_scores.csv",index=False)


if __name__ == "__main__":
    main()
```

## annual/code/summarize.py

```python
"""Paired conditional uncertainty on the locked evaluation sample."""
from pathlib import Path
import json
import re

import numpy as np
import pandas as pd

from sensitivity import PACKAGE, OUT


KEYS = ["ticker","horizon","fold","date","target_date","observation_id"]
LENGTHS = [5,10,20,40,60]
NEW = ["Expanded31","NoLevels28","ObsDate31"]
PAIRS = [("Expanded31","XGBoost"),("Expanded31","Zero"),("Expanded31","HistoricalMean"),
         ("Expanded31","Ridge"),("NoLevels28","Expanded31"),("ObsDate31","Expanded31")]


def paired_resample(years, losses, length, rng, draws=10000):
    total=np.zeros((draws,losses.shape[1]))
    for year in np.unique(years):
        a=losses[years==year]
        n=len(a)
        k=(n+length-1)//length
        starts=rng.integers(0,n,size=(draws,k))
        ids=((starts[:,:,None]+np.arange(length))%n).reshape(draws,-1)[:,:n]
        total+=a[ids].sum(axis=1)
    return total/len(losses)


def finite(x):
    if isinstance(x,np.generic):
        return x.item()
    raise TypeError(type(x).__name__)


def main():
    orig=pd.read_csv(PACKAGE/"results/predictions_8_models.csv")
    new=pd.read_csv(OUT/"sensitivity_predictions.csv")
    old_s=pd.read_csv(PACKAGE/"results/pooled_metrics.csv")
    q=pd.read_csv(OUT/"reproduction_audit.csv")
    assert len(q)==63 and q.inner_folds.sum()==252
    p=pd.concat([orig,new],ignore_index=True)
    assert not p.duplicated(["observation_id","model"]).any()
    ys=p.pivot(index=KEYS,columns="model",values="actual")
    assert ys.shape==(14871,11) and not ys.isna().any().any()
    np.testing.assert_allclose(ys.to_numpy(),np.repeat(ys.Zero.to_numpy()[:,None],11,axis=1),rtol=0,atol=1e-13)
    g=p.pivot(index=KEYS,columns="model",values="predicted")
    g["actual"]=ys.Zero
    g=g.reset_index()
    assert np.isfinite(g[ys.columns]).all().all()
    rng=np.random.default_rng(20261113)
    pooled, intervals, annual, paths=[],[],[],[]
    for (tk,h),d in g.groupby(["ticker","horizon"],sort=True):
        d=d.sort_values("date")
        loss={m:np.square(d[m].to_numpy()-d.actual.to_numpy()) for m in ys.columns}
        baseline=loss["Zero"].sum()
        for m,s in loss.items():
            pooled.append(dict(ticker=tk,horizon=h,model=m,n=len(d),rmse=np.sqrt(s.mean()),
                               r2_vs_zero=1-s.sum()/baseline,
                               r2_vs_mean=1-s.sum()/loss["HistoricalMean"].sum()))
            if m in NEW or m in {"XGBoost","Ridge","AR1","Lasso","HistoricalMean","Zero"}:
                for yr in sorted(d.fold.unique()):
                    annual.append(dict(ticker=tk,horizon=h,model=m,fold=yr,
                                       rmse=np.sqrt(s[d.fold.to_numpy()==yr].mean())))
        pairs=PAIRS
        paired=np.column_stack([loss[a]-loss[b] for a,b in pairs])
        for bl in LENGTHS:
            b=paired_resample(d.fold.to_numpy(),paired,bl,rng)
            c=np.quantile(b,[.025,.975,.05/18,1-.05/18],axis=0,method="linear")
            for i,(a,j) in enumerate(pairs):
                intervals.append(dict(ticker=tk,horizon=h,model=a,reference=j,block=bl,
                                      mean=paired[:,i].mean(),lo=c[0,i],hi=c[1,i],lo_bonf9=c[2,i],hi_bonf9=c[3,i]))
        xy=d[KEYS].copy()
        for m in ["Zero","HistoricalMean","AR1","Lasso","Ridge","XGBoost","Expanded31","DynReg-ARMA"]:
            xy[f"CSED_{m}"]=np.cumsum(loss["Zero"]-loss[m])/baseline
        paths.append(xy)
    po=pd.DataFrame(pooled)
    ci=pd.DataFrame(intervals)
    old_cmp=po.merge(old_s,on=["ticker","horizon","model"])
    np.testing.assert_allclose(old_cmp.rmse_x,old_cmp.rmse_y,rtol=0,atol=1e-13)
    np.testing.assert_allclose(old_cmp.r2_vs_zero,old_cmp.r2zero,rtol=0,atol=1e-13)
    po.to_csv(OUT/"pooled_rmse.csv",index=False)
    ci.to_csv(OUT/"paired_intervals.csv",index=False)
    pd.DataFrame(annual).to_csv(OUT/"annual_rmse.csv",index=False)
    pd.concat(paths,ignore_index=True).to_csv(OUT/"csed_data.csv",index=False)
    choices=pd.read_csv(OUT/"selected_parameters.csv")
    report=dict(
        reproduction={"outer_splits":len(q),"inner_splits":int(q.inner_folds.sum()),
                      "old_cv_matches":int(q.old_cv_matches.sum()),"max_difference":float(q.old_refit_max_abs.max()),
                      "old_refits_within_1e7":int((q.old_refit_max_abs<=1e-7).sum())},
        selection={m:dict(n_under_100=int((v.rounds<100).sum()),n_at_1=int((v.rounds==1).sum()),
                          n_depth_1=int((v.depth==1).sum()),n_at_eta_min=int((v.eta==.005).sum()),
                          n_rounds={str(k):int(vv) for k,vv in v.rounds.value_counts().items()})
                   for m,v in choices.groupby("model")},
        contrasts={},
    )
    mat=po.pivot(index=["ticker","horizon"],columns="model",values="rmse")
    print(mat[["Zero","HistoricalMean","Ridge","XGBoost",*NEW]].to_string(float_format=lambda t:f"{t:.9f}"))
    for a,b in PAIRS:
        point=ci.query("model==@a and reference==@b and block==40")
        pct=100*(mat[a]/mat[b]-1)
        ordered=point.set_index(["ticker","horizon"]).reindex(pct.index)
        out=dict(n_lower=int((pct<0).sum()),n_higher=int((pct>0).sum()),
                 n_point_lower=int((ordered.hi<0).sum()),n_point_higher=int((ordered.lo>0).sum()),
                 n_family_lower=int((ordered.hi_bonf9<0).sum()),n_family_higher=int((ordered.lo_bonf9>0).sum()),
                 min_pct=float(pct.min()),max_pct=float(pct.max()),
                 rows=[dict(ticker=k[0],horizon=int(k[1]),pct=float(v),
                            mean=float(ordered.loc[k,"mean"]),lo=float(ordered.loc[k,"lo"]),
                            hi=float(ordered.loc[k,"hi"]),lo_bonf9=float(ordered.loc[k,"lo_bonf9"]),
                            hi_bonf9=float(ordered.loc[k,"hi_bonf9"]))
                       for k,v in pct.items()])
        report["contrasts"][f"{a}__{b}"]=out
        print(f"{a} vs {b}",{k:v for k,v in out.items() if k!="rows"},
              {f"{k[0]}/{k[1]}":round(v,5) for k,v in pct.items()})
    (OUT/"summary.json").write_text(json.dumps(report,indent=2,default=finite)+"\n")
    print("selections",report["selection"])
    print("reproduction",report["reproduction"])


if __name__=="__main__":
    main()
```

## phase1/compound.py

```python
"""Independent reconstruction of staggered weights, paired CAGR intervals."""
from pathlib import Path
src=Path(__file__).resolve().parent
exec((src/'run.py').read_text().split('mcsrows=[]')[0])
E=pd.read_csv(out/'economic.csv').query('rule=="staggered" and cost_bp==10')
rows=[]
for ti,(t,x) in enumerate(w.groupby('ticker')):
    d=x[x.horizon==1]
    r=np.expm1(d.actual.values[1:])
    W=draws(d.fold.values[1:],40,np.random.default_rng(seed+700+ti))
    for h,g in x.groupby('horizon'):
        L=max(h-1,1)
        zt=np.zeros((len(r),9))
        for shift in range(L):
            s=(g.iloc[:len(r)][models].values>0)
            zt[shift:shift+len(s),:8]+=s/L
        zt[:,-1]=1.
        change=np.diff(np.vstack([np.zeros(9),zt,np.zeros(9)]),axis=0)
        change[1:]-=zt*(1-zt)*r[:,None]/(1+zt*r[:,None])
        cost=.001*abs(change)
        cost[-2]+=cost[-1]
        logged=np.log1p(zt*r[:,None]-cost[:-1])
        cg=np.expm1(logged.mean(0)*252)
        paths=np.expm1((252/len(r))*(W@logged))
        diff=paths-paths[:,[-1]]
        for j,m in enumerate(models+['BuyHold']):
            v=E.query('ticker==@t and horizon==@h and model==@m').iloc[0]
            assert abs(cg[j]-v.CAGR)<1e-10
            lo,hi=ci(diff[:,j]);la,ua=ci(diff[:,j],63)
            rows.append(dict(ticker=t,horizon=h,model=m,CAGR=cg[j],BH_CAGR=cg[-1],delta=cg[j]-cg[-1],lo=lo,hi=hi,lo63=la,hi63=ua))
write(rows,'compound_10bp')
print(pd.DataFrame(rows).query('delta>0').to_string())
```

## phase1/run.py

```python
"""Run with python run.py /path/to/folder/containing/two/zip/files"""
import os
for var in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS']:os.environ[var]='1'
from pathlib import Path
import pandas as pd,numpy as np,sys,zipfile,hashlib,json
folder=Path(sys.argv[1])
out=Path(__file__).resolve().parent/'results';out.mkdir(exist_ok=True)
B=10000
seed=20261225
models=['Zero','HistoricalMean','AR1','RWDrift','Ridge','Lasso','DynReg-ARMA','Expanded31']
allm=models+['XGBoost','ObsDate31','NoLevels28']
files=['MASTER2027_Analysis_and_Figure_Data_20261109.zip','MASTER2027_Sensitivity_Audit.zip']
z=[zipfile.ZipFile(folder/f) for f in files]
def read(k,n):
    names=[f for f in z[k].namelist() if f.endswith('/'+n+'.csv')]
    assert len(names)==1
    return pd.read_csv(z[k].open(names[0]))
p=pd.concat([read(0,'predictions_8_models'),read(1,'sensitivity_predictions')])
keys=['ticker','horizon','fold','date','target_date','observation_id']
y0=p.pivot(index=keys,columns='model',values='actual')[allm]
w=p.pivot(index=keys,columns='model',values='predicted')[allm]
assert len(p)==14871*11 and w.shape==(14871,11) and np.isfinite(w).all().all()
assert np.max(np.abs(y0.values-y0.Zero.values[:,None]))<1e-13
assert (w.Zero==0).all() and (w[models[1:]]!=0).all().all()
w['actual']=y0.Zero; w=w.reset_index()
assert w.observation_id.is_unique and (w.fold==w.date.str[:4].astype(int)).all()
ref=read(1,'pooled_rmse').set_index(['ticker','horizon','model'])
hist={h:read(0,'model_ready_h'+str(h)) for h in [1,5,20]}
def draws(years,L,rng):
    # Paired circular block bootstrap frequencies. No crossing of year boundaries unless pooled.
    weights=np.empty((B,len(years)),np.float64)
    for yr in np.unique(years):
        ids=np.flatnonzero(years==yr);n=len(ids);k=(n+L-1)//L
        starts=rng.integers(n,size=(B,k));ends=starts+L;ends[:,-1]-=L*k-n
        inc=np.zeros((B,n+1),np.int16)
        rows=np.arange(B)[:,None]
        np.add.at(inc,(rows,starts),1);np.add.at(inc,(rows,ends%n),-1)
        inc[:,0]+=(ends>=n).sum(1).astype('int16')
        wt=np.cumsum(inc[:,:n],axis=1,dtype=np.int16)
        assert (wt.sum(1)==n).all() and wt.min()>=0
        weights[:,ids]=wt
    return weights
def mcs(loss,names,W):
    # Collapse numerically identical forecast losses, preserving all aliases.
    keep=[];aliases={}
    for j in range(len(names)):
        same=next((i for i in keep if np.max(abs(loss[:,j]-loss[:,i]))<1e-15),None)
        if same is None:keep.append(j);aliases[j]=[names[j]]
        else:aliases[same].append(names[j])
    X=loss[:,keep];mu=X.mean(0)
    b=W@(X-mu)/len(X)
    dif=b[:,:,None]-b[:,None,:]
    sd=np.sqrt(np.mean(dif**2,axis=0))
    np.fill_diagonal(sd,1)
    assert sd.min()>0
    obs=(mu[:,None]-mu[None,:])/sd
    sim=dif/sd
    active=list(range(len(keep)));prev=0
    while len(active)>1:
        ix=np.ix_(active,active)
        t=obs[ix];v=t.max()
        null=sim[:,ix[0],ix[1]].max(axis=(1,2))
        raw=(1+(null>=v).sum())/(B+1);prev=max(prev,raw)
        worst=active.pop(t.max(axis=1).argmax())
        for name in aliases[keep[worst]]: yield name,len(active)+1,v,raw,prev
    for name in aliases[keep[active[0]]]:yield name,1,0,1,1
def ci(a,k=1):
    return np.nanquantile(a,[.025/k,1-.025/k],axis=0)
def ratio(W,q,mask):
    den=W@mask.astype(float)
    return (W@(q*mask[:,None]))/np.where(den==0,np.nan,den)[:,None]
def write(tab,name):
    pd.DataFrame(tab).to_csv(out/(name+'.csv'),index=False,float_format='%.12g')
def econ(t,h,x,d,W):
    # Signal after close t, first fill at close t+1. Daily target weights.
    # Position set at close t+1 earns the observed return from close t+1 to t+2.
    r=np.expm1(d.actual.values[1:]);n=len(r)
    for rule,width in [('staggered',max(1,h-1)),('daily',1)]:
        if width==1 and rule=='daily':continue
        sig=(x[models].values>0).astype(float)
        pos=np.column_stack([np.convolve(s,np.ones(width)/width)[:n] for s in sig.T])
        assert len(pos)==n
        pos=np.column_stack([pos,np.ones(n)])
        names=models+['BuyHold']
        gross=pos*r[:,None]
        drift=pos*(1+r[:,None])/(1+gross)
        turn=abs(pos-np.vstack([np.zeros(pos.shape[1]),drift[:-1]]))
        turn[-1]+=drift[-1]
        for bp in [0,5,10,20,30]:
            net=gross-turn*bp/10000
            assert net.min()>-1
            av=net.mean(0)*252
            sd=net.std(0,ddof=1)*np.sqrt(252)
            cagr=np.expm1(np.log1p(net).mean(0)*252)
            boot=W@net*(252/n)
            vs=boot-boot[:,[-1]]
            lo,hi=ci(vs);l2,u2=ci(vs,63);l0,u0=ci(boot,63)
            # Exposure-matched passive diagnostic uses the ex-post mean stock weight
            xp=pos.mean(0)
            for j,m in enumerate(names):
                economic.append(dict(ticker=t,horizon=h,rule=rule,model=m,cost_bp=bp,days=n,exposure=xp[j],
                    annual_oneway_turnover=turn[:,j].sum()*252/n,annual_arith=av[j],annual_vol=sd[j],
                    daily_sharpe_sqrt252=av[j]/sd[j] if sd[j]>0 else None,CAGR=cagr[j],
                    delta_CAGR_BH=cagr[j]-cagr[-1],delta_arith_BH=av[j]-av[-1],
                    delta_arith_BH_lo=lo[j],delta_arith_BH_hi=hi[j],delta_arith_BH_lo63=l2[j],
                    delta_arith_BH_hi63=u2[j],arith_lo63=l0[j],arith_hi63=u0[j],
                    delta_arith_scaled_BH=av[j]-xp[j]*av[-1]))
mcsrows=[];stats=[];economic=[];temporal=[];grid=[];errors=[];agg=[]
for ti,(t,d0) in enumerate(w.groupby('ticker')):
    d=d0[d0.horizon==1].sort_values('date').reset_index(drop=True)
    assert np.array_equal(d.target_date.values[:-1],d.date.values[1:])
    dayW=draws(d.fold.values[1:],40,np.random.default_rng(seed+ti+700))
    for h,x in d0.groupby('horizon'):
        print(t,h,flush=True)
        x=x.sort_values('date').reset_index(drop=True)
        base=dict(ticker=t,horizon=h);n=len(x)
        assert n==1661-h and np.array_equal(x.date,d.date[:n]) and np.array_equal(x.target_date,d.target_date[h-1:])
        y=x.actual.values;pred=x[allm].values
        assert abs(np.convolve(d.actual,np.ones(h),'valid')-y).max()<1e-12
        loss=(pred-y[:,None])**2;rmse=np.sqrt(loss.mean(0));aerr=np.abs(pred-y[:,None])
        for j,m in enumerate(allm):
            errors.append(abs(rmse[j]-ref.loc[(t,h,m),'rmse']))
        Y=x.fold.values
        def gen(L,pooled=False):
            return draws(Y*0 if pooled else Y,L,np.random.default_rng([seed,ti,h,L,int(pooled)]))
        for L,pooled in [(40,False),(20,False),(60,False),(40,True),(5,False),(10,False)]:
            W=gen(L,pooled)
            for g,j in [('expanded',7),('original',8)]:
                ids=list(range(7))+[j]
                for name,k,tr,pr,pa in mcs(loss[:,ids],[allm[i] for i in ids],W):
                    mcsrows.append(dict(**base,grid=g,block=L,pooled=pooled,model=name,k=k,TR=tr,raw_p=pr,mcs_p=pa,retain95=pa>=.05))
            del W
        W=gen(40)
        econ(t,h,x,d,dayW)
        # Direction and tail comparisons
        nz=y!=0
        hit=(pred*y[:,None]>0).astype(float)
        up=(y>0).astype(float)
        da=hit[nz].mean(0)
        db=ratio(W,hit-up[:,None],nz)
        cutoff=np.quantile(y,.05)
        pre=hist[h].query('ticker==@t and target_date < "2020-01-01"').y
        qpre=pre.quantile(.05)
        tail=y<=cutoff;preT=y<=qpre
        md=aerr-aerr[:,[0]]
        tb=ratio(W,md,tail)
        mb=W@(loss-loss[:,[0]])/n
        def intervals(D):
            l,u=ci(D);la,ua=ci(D,63)
            return [(l[j],u[j],la[j],ua[j]) for j in range(len(allm))]
        c1,c2,c3=map(intervals,[db,tb,mb])
        for j,m in enumerate(allm[:8]):
            row=dict(**base,model=m,n=n,rmse=rmse[j],gain_pct=100*(1-rmse[j]/rmse[0]),best=j==rmse[:8].argmin(),
                     n_nonflat=nz.sum(),DA=da[j] if j else None,always_up=up[nz].mean(),
                     delta_DA=da[j]-up[nz].mean() if j else None,
                     q05=cutoff,n_tail=tail.sum(),tail_MAE=aerr[tail,j].mean(),delta_tail=md[tail,j].mean(),
                     pre2020_q05=qpre,n_pretail=preT.sum(),delta_pretail=md[preT,j].mean(),
                     delta_MSE=loss[:,j].mean()-loss[:,0].mean())
            for a,c in [('DA',c1),('tail',c2),('MSE',c3)]:
                for suf,v in zip(['lo','hi','lo63','hi63'],c[j]):row['delta_'+a+'_'+suf]=v if j or a!='DA' else None
            stats.append(row)
        for j in [7,8]:
            delta=loss[:,j]-loss[:,4]
            low,high=ci(W@delta/n,9)
            grid.append(dict(**base,model=allm[j],MSE_diff_Ridge=delta.mean(),lo9=low,hi9=high))
        if h==20:
            early=Y<=2021
            for j,k in [(7,4),(7,9),(4,0),(7,0),(7,10)]:
                delta=loss[:,j]-loss[:,k]; contrast=[]
                for label,mask in [('early',early),('late',~early),('all',Y>0)]+[(str(yr),Y==yr) for yr in sorted(set(Y))]:
                    b=W@(delta*mask)/mask.sum()
                    l,u=ci(b)
                    if label in ['early','late']:contrast.append(b)
                    temporal.append(dict(**base,first=allm[j],second=allm[k],period=label,n=mask.sum(),sd_return=y[mask].std(ddof=1),
                        mean_diff_x1e4=delta[mask].mean()*1e4,lo=l*1e4,hi=u*1e4,sum_diff=delta[mask].sum(),
                        rmse_first=np.sqrt(loss[mask,j].mean()),rmse_second=np.sqrt(loss[mask,k].mean())))
                l,u=ci(contrast[0]-contrast[1])
                agg.append(dict(**base,first=allm[j],second=allm[k],early_share=delta[early].sum()/delta.sum(),
                     early_minus_late_x1e4=1e4*(delta[early].mean()-delta[~early].mean()),lo=l*1e4,hi=u*1e4))
        del W
assert max(errors)<1e-13
for v,k in [(mcsrows,'MCS'),(stats,'forecast'),(grid,'grid_check'),(economic,'economic'),(temporal,'periods'),(agg,'period_contrast')]:write(v,k)
audit=dict(n_keys=len(w),rows=len(p),max_rmse_diff=max(errors),seed=seed,replications=B,numpy=np.__version__,pandas=pd.__version__,sha256={f:hashlib.sha256((folder/f).read_bytes()).hexdigest() for f in files})
(out/'audit.json').write_text(json.dumps(audit,indent=2))
```

## phase1/tails.py

```python
from pathlib import Path
src=Path(__file__).resolve().parent
exec((src/'run.py').read_text().split('mcsrows=[]')[0])
rows=[]
for (t,h),x in w.groupby(['ticker','horizon']):
    y=x.actual.to_numpy()
    for m in models[1:]:
        f=x[m].to_numpy()
        for label,mask in [('down',y<=np.quantile(y,.05)),('up',y>=np.quantile(y,.95)),('middle',(y>np.quantile(y,.05))&(y<np.quantile(y,.95)))]:
            delta=np.abs(f-y)-abs(y)
            rows.append(dict(ticker=t,horizon=h,model=m,region=label,n=mask.sum(),delta_MAE=delta[mask].mean(),mean_pred=f[mask].mean(),negative_sign=(f[mask]<0).mean(),delta_MSE=((f-y)**2-y**2)[mask].mean()))
write(rows,'tails_both')
```

## phase1/verify.py

```python
from pathlib import Path
import numpy as np,pandas as pd,sys
src=Path(__file__).resolve().parent
exec((src/'run.py').read_text().split('mcsrows=[]')[0])
def csv(n):return pd.read_csv(out/(n+'.csv'))
# Direct index-based bootstrap check 
yy=np.repeat([2020,2021],[201,127])
rng=np.random.default_rng(255)
W=draws(yy,40,np.random.default_rng(255))
for y in [2020,2021]:
    n=(yy==y).sum()
    ids=(rng.integers(n,size=(B,(n+39)//40))[:,:,None]+np.arange(40))%n
    for i in range(0,B,101):
        assert np.array_equal(W[i,yy==y],np.bincount(ids[i].ravel()[:n],minlength=n))
# Confirm MCS decisions independently from pair-wise centered draws
M=csv('MCS').query('block==40 and ~pooled')
for (t,h),x in w.groupby(['ticker','horizon']):
    ti=['GAS','PVD','PVS'].index(t)
    W=draws(x.fold.values,40,np.random.default_rng([seed,ti,h,40,0]))
    for g,tree in [('expanded','Expanded31'),('original','XGBoost')]:
        names=models[:7]+[tree]
        L=x[names].sub(x.actual,axis=0).pow(2)
        dup={}
        for i,m in enumerate(names):
            for old in names[:i]:
                if np.allclose(L[m],L[old],atol=1e-15,rtol=0):
                    dup[m]=old
                    break
        if dup:print(t,h,g,dup,flush=True)
        names=[m for m in names if m not in dup]
        keep=names.copy()
        from itertools import combinations
        pairs=list(combinations(names,2))
        D=np.column_stack([L[u]-L[v] for u,v in pairs])
        MD=D.mean(0)
        DB=W@D/len(x)-MD
        SE=np.sqrt((DB**2).mean(0))
        assert SE.min()>0
        while len(keep)>1:
            ix=[i for i,(u,v) in enumerate(pairs) if u in keep and v in keep]
            j=ix[np.argmax(abs(MD[ix]/SE[ix]))]
            P=(1+np.sum(np.max(abs(DB[:,ix]/SE[ix]),axis=1)>=abs(MD[j]/SE[j])))/(B+1)
            if P>=.05:break
            keep.remove(pairs[j][int(MD[j]<0)])
        keep.extend([m for m,o in dup.items() if o in keep])
        assert set(keep)==set(M.query('ticker==@t and horizon==@h and grid==@g and retain95').model)
    daily=w.query('ticker==@t and horizon==1').actual.to_numpy()
    E=csv('economic').query('ticker==@t and horizon==@h and rule=="staggered"')
    bh=E.query('model=="BuyHold" and cost_bp==0').iloc[0]
    assert abs(bh.CAGR-np.expm1(daily[1:].mean()*252))<1e-10
    assert E.query('model=="Zero"').CAGR.eq(0).all()
    for m in models:
        assert (E.query('model==@m').sort_values('cost_bp').CAGR.diff().dropna()<=0).all()
    if h>1:
        hold=max(1,h-1)
        assert len(x)+hold-1==len(daily)-1
        for m in models[1:]:
            sign=(x[m].values>0).astype(float)
            assert abs(E.query('model==@m').exposure.iloc[0]-sign.sum()/(len(daily)-1))<1e-10
print('PASS: circular block indices, 18 MCS sets, cash, compounded buy-and-hold, staggered exposure and cost monotonicity')
```

## phase2/check.py

```python
from fit import *
def csv(n):return pd.read_csv(out/(n+'.csv'))
w=csv('predictions')
lp=csv('parameters')
inner=csv('inner')
cv=csv('cv')
assert (inner.last_label_fit<inner.first_validation).all() and (inner.last_label_valid<inner.cutoff).all()
assert (lp.last_mature<lp.cutoff).all() and (lp['first']>=lp.cutoff).all()
assert w.groupby(['ticker','horizon']).size().values.tolist()==[1660,1656,1641]*3
for m in ['EN','Ridge','Exp','Orig']:
 assert (w[w.q==1][m+'_Q']==w[w.q==1][m+'_A']).all()
 assert (w[w.q==1][m+'_F']==w[w.q==1][m+'_A']).all()
assert lp.enet_check.max()<1e-6
stored=read(0,'input/outer_split_audit').query('feature_set=="With_Brent"')
ref=lp.query('q==1 and model=="Exp"').merge(stored,left_on=['ticker','horizon','year'],right_on=['ticker','horizon','fold'],validate='1:1')
assert len(ref)==63 and (ref.n_train_x==ref.n_train_y).all() and (ref.last_mature==ref.train_target_last).all()
p=read(1,'selected_parameters').query('model=="Expanded31"')
ref=lp.query('q==1 and model=="Exp"').merge(p,left_on=['ticker','horizon','year'],right_on=['ticker','horizon','fold'],validate='1:1')
assert all(grid[int(r.index)]==(r.depth,r.eta,r.min_child_weight,r.rounds) for r in ref.itertuples())
for row in lp.itertuples():
 a=cv[(cv.ticker==row.ticker)&(cv.horizon==row.horizon)&(cv.cutoff==row.cutoff)].values[0,3:].astype(float)
 l,r={'Exp':(0,72),'Orig':(0,24),'Ridge':(72,97),'EN':(97,172)}[row.model]
 assert np.isclose(a[l:r].min(),row.cv_rmse,rtol=1e-11,atol=0)
print('Verified 243 outer quarterly splits and',len(inner),'inner validation slices. Annual 63 original split counts and expanded parameters identical. Max annual CV difference',abs(ref.cv_rmse-ref.inner_rmse).max())
print('Max independently refit ElasticNet prediction discrepancy',lp.enet_check.max())
print('Matched 14871 targets. All Q1 forecasts identical to annual.')
s=csv('metrics');a=csv('attribution2020');p=csv('paired')
for (t,h),x in w.groupby(['ticker','horizon']):
 y=x.y.to_numpy()
 for m in ['EN_A','EN_Q','Ridge_A','Orig_A','Exp_A','Exp_Q','Exp_F','Ridge_Q']:
  r=s.query('ticker==@t and horizon==@h and period=="full" and model==@m').iloc[0]
  v=x[m].to_numpy()
  assert abs(r.rmse-np.linalg.norm(v-y)/np.sqrt(len(y)))<1e-12
  assert abs(r.excess_mse_vs_zero-r.bias_sq-r.var_pred-r.minus2cov+r.actual_mean**2)<1e-12
 val=s.query('ticker==@t and horizon==@h and model=="Exp_A" and period=="2020"').iloc[0]
 assert abs(a.query('ticker==@t and horizon==@h and quarter_0_all==0').signed_excess_mse_component.sum()-val.excess_mse_vs_zero)<1e-8
print('RMSE, analytical decomposition and 2020 contribution sums verified.')
```

## phase2/diagnose.py

```python
from fit import *
selected=read(1,'selected_parameters')
sens=read(1,'sensitivity_predictions')
rows=[];attrib=[];ablate=[];candidates=[];preds=[]
for h in [20,5,1]:
 for t,d in read(0,'model_ready_h'+str(h)).groupby('ticker'):
  d=d.sort_values('date').reset_index(drop=True)
  d=d[d.date>='2017-01-01']
  train=d[d.target_date<'2020-01-01'];test=d[d.date.str.startswith('2020')]
  y=test.y.values
  feats=list(d.columns[4:]);assert len(feats)==31
  sel=selected.query('ticker==@t and horizon==@h and fold==2020').set_index('model')
  ref=sens.query('ticker==@t and horizon==@h and fold==2020').pivot(index='date',columns='model',values='predicted').loc[test.date]
  def key(label):
   v=sel.loc[label]
   return int(v.depth),v.eta,int(v.min_child_weight),int(v.rounds)
  pars=key('Expanded31');other=key('NoLevels28')
  def calc(cols,p):
   mod=xmodel(train[cols].values,train.y.values,p)
   xt=xb.DMatrix(test[cols].values,nthread=1)
   return mod.predict(xt).astype(float),mod,xt
  f,mod,xt=calc(feats,pars)
  assert max(abs(f-ref.Expanded31))<1e-7
  base=np.mean((f-y)**2)
  phi=mod.predict(xt,pred_contribs=True).astype(float)
  assert np.max(abs(f-phi.sum(axis=1)))<1e-5
  for q in range(5):
   ix=np.ones(len(f),bool) if q==0 else pd.to_datetime(test.date).dt.quarter.values==q
   for k,col in enumerate(feats+['intercept']):
    oob=np.mean((test[col].values[ix]<train[col].min())|(test[col].values[ix]>train[col].max())) if col!='intercept' else 0
    attrib.append([t,h,q,col,oob,phi[ix,k].mean(),np.mean(abs(phi[ix,k])),np.mean(phi[ix,k]*(f[ix]-2*y[ix]))])
  for label,drop,p in [('full',[],pars),('full_alt_params',[],other),('no_levels_fixed',levels,pars),('no_levels_retuned',levels,other)]+[('drop_'+a,[a],pars) for a in levels]+[('rounds_'+str(r),[],(*pars[:3],r)) for r in [1,5,20,50,100]]:
   pred,_,_=calc([c for c in feats if c not in drop],p)
   if label=='no_levels_retuned':assert max(abs(pred-ref.NoLevels28))<1e-7
   l=np.mean((pred-y)**2)
   ablate.append([t,h,label,*p,np.sqrt(l),100*(np.sqrt(l/base)-1),pred.mean(),pred.std(),l-np.mean(y*y)])
   if h==20:
    for dt,u,v in zip(test.date,y,pred):preds.append([t,h,dt,label,u,v])
  print(t,h,pars,other,flush=True)
save(pd.DataFrame(attrib,columns=['ticker','horizon','quarter_0_all','feature','outside_train_range','mean_phi','mean_abs_phi','signed_excess_mse_component']),'attribution2020')
save(pd.DataFrame(ablate,columns=['ticker','horizon','scenario','depth','eta','child','rounds','rmse','change_pct_vs_full','mean','sd','excess_mse']),'ablation2020')
save(pd.DataFrame(preds,columns=['ticker','horizon','date','scenario','actual','prediction']),'ablation_paths20')
```

## phase2/en_supplement.py

```python
"""Follow-up of the additional ElasticNet specification under the previous diagnostic rules."""
from pathlib import Path
from eval_models import draws,ci
import pandas as pd,numpy as np
out=Path(__file__).parent/'results'
df=pd.read_csv(out/'predictions.csv')
rows=[]
for ti,(t,g) in enumerate(df.groupby('ticker')):
    d=g[g.horizon==1].sort_values('date');r=np.expm1(d.y.to_numpy()[1:])
    W=draws(d.year.values[1:],40,np.random.default_rng(20261225+ti+700))
    for h,x in g.groupby('horizon'):
        x=x.sort_values('date')
        y=x.y.to_numpy();tail=y<=np.quantile(y,.05);nz=y!=0
        assert np.max(abs(np.convolve(d.y,np.ones(h),'valid')-y))<1e-12
        U=draws(x.year.values,40,np.random.default_rng([20261225,ti,h,40,0]))
        for m in ['EN_A','EN_Q','Lasso','Ridge_A','Exp_Q']:
            f=x[m].to_numpy();width=max(h-1,1)
            pos=np.convolve((f>0).astype(float),np.ones(width)/width)[:len(r)]
            assert len(pos)==len(r) and (f!=0).all()
            gross=pos*r;drift=pos*(1+r)/(1+gross)
            turn=abs(pos-np.r_[0,drift[:-1]]);turn[-1]+=drift[-1]
            net=gross-.001*turn
            bh=r.copy();bh[[0,-1]]-=.001
            CAGR=lambda a:np.expm1(np.log1p(a).mean()*252)
            cd=np.expm1((252/len(r))*(W@np.log1p(net)))-np.expm1((252/len(r))*(W@np.log1p(bh)))
            dd=(U@(((f*y)>0).astype(float)-(y>0)))/(U@nz.astype(float))
            td=(U@((abs(y-f)-abs(y))*tail))/(U@tail.astype(float))
            bounds={}
            for var,values in [('CAGR_diff',cd),('DA_diff',dd),('tail_diff',td)]:
                for k in [1,9]:
                    lower,upper=ci(values,k)
                    bounds[var+'_lo'+str(k)]=lower
                    bounds[var+'_hi'+str(k)]=upper
            rows.append(dict(**bounds,ticker=t,horizon=h,model=m,DA=(f[nz]*y[nz]>0).mean(),always_up=(y[nz]>0).mean(),
                tail_MAE_diff=np.mean(abs(y[tail]-f[tail])-abs(y[tail])),CAGR_10bp=CAGR(net),buy_hold_10bp=CAGR(bh),turnover_annual=252*turn.mean()))
        del U
    del W
s=pd.DataFrame(rows);s.to_csv(out/'en_supplement.csv',index=False)
print(s.query('ticker=="GAS" and horizon==20').to_string())
```

## phase2/eval_models.py

```python
from fit import out,pd,np,save,read
B=10000
def draws(years,L,rng):
    # Paired circular block bootstrap frequencies. No crossing of year boundaries unless pooled.
    weights=np.empty((B,len(years)),np.float64)
    for yr in np.unique(years):
        ids=np.flatnonzero(years==yr);n=len(ids);k=(n+L-1)//L
        starts=rng.integers(n,size=(B,k));ends=starts+L;ends[:,-1]-=L*k-n
        inc=np.zeros((B,n+1),np.int16)
        rows=np.arange(B)[:,None]
        np.add.at(inc,(rows,starts),1);np.add.at(inc,(rows,ends%n),-1)
        inc[:,0]+=(ends>=n).sum(1).astype('int16')
        wt=np.cumsum(inc[:,:n],axis=1,dtype=np.int16)
        assert (wt.sum(1)==n).all() and wt.min()>=0
        weights[:,ids]=wt
    return weights
def mcs(loss,names,W):
    # Collapse numerically identical forecast losses, preserving all aliases.
    keep=[];aliases={}
    for j in range(len(names)):
        same=next((i for i in keep if np.max(abs(loss[:,j]-loss[:,i]))<1e-15),None)
        if same is None:keep.append(j);aliases[j]=[names[j]]
        else:aliases[same].append(names[j])
    X=loss[:,keep];mu=X.mean(0)
    b=W@(X-mu)/len(X)
    dif=b[:,:,None]-b[:,None,:]
    sd=np.sqrt(np.mean(dif**2,axis=0))
    np.fill_diagonal(sd,1)
    assert sd.min()>0
    obs=(mu[:,None]-mu[None,:])/sd
    sim=dif/sd
    active=list(range(len(keep)));prev=0
    while len(active)>1:
        ix=np.ix_(active,active)
        t=obs[ix];v=t.max()
        null=sim[:,ix[0],ix[1]].max(axis=(1,2))
        raw=(1+(null>=v).sum())/(B+1);prev=max(prev,raw)
        worst=active.pop(t.max(axis=1).argmax())
        for name in aliases[keep[worst]]: yield name,len(active)+1,v,raw,prev
    for name in aliases[keep[active[0]]]:yield name,1,0,1,1
def ci(a,k=1):
    return np.nanquantile(a,[.025/k,1-.025/k],axis=0)
if __name__=='__main__':
 df=pd.read_csv(out/'predictions.csv')
 names=['Zero','HistoricalMean','AR1','RWDrift','Lasso','DynReg-ARMA','Ridge_A','Exp_A','EN_A']
 compare=[(m+'_'+s,'Zero') for m in ['EN','Exp','Orig','Ridge'] for s in 'AQF']+[(m+'_'+s,m+'_'+v) for m in ['Exp','Orig','Ridge','EN'] for s,v in [('Q','A'),('F','A'),('Q','F')]]+[(m+'_'+s,'Ridge_'+s) for m in ['Exp','Orig','EN'] for s in 'AQF']+[('EN_A','Lasso'),('Exp_A','Orig_A'),('Exp_Q','Orig_Q'),('Exp_F','Orig_F')]
 C=[];summary=[];sets=[]
 for i,((t,h),d) in enumerate(df.groupby(['ticker','horizon'])):
  d=d.sort_values('date').reset_index(drop=True)
  ys=d.year.values
  allnames=list(dict.fromkeys(names+[m for pair in compare for m in pair]+['ObsDate31','NoLevels28']))
  loss=d[allnames].sub(d.y,axis=0)**2
  dif=np.column_stack([loss[l]-loss[r] for l,r in compare])
  for label,idx in [('full',ys>=2020),('2020-21',ys<2022),('2022+',ys>=2022)]+[(str(y),ys==y) for y in range(2020,2027)]+[('2020Q'+str(q),(ys==2020)&(d.q==q)) for q in range(1,5)]:
   x=d.loc[idx];y=x.y.to_numpy()
   for m in allnames:
    f=x[m].to_numpy();sse=loss.loc[idx,m].sum()
    summary.append(dict(ticker=t,horizon=h,period=label,model=m,n=len(x),rmse=np.sqrt(sse/len(x)),gain_pct=100*(1-np.sqrt(sse/(y@y))),actual_mean=y.mean(),actual_sd=y.std(),pred_mean=f.mean(),pred_sd=f.std(),bias_sq=(f.mean()-y.mean())**2,var_pred=f.var(),minus2cov=-2*((y-y.mean())@(f-f.mean()))/len(y),corr=np.corrcoef(y,f)[0,1] if f.std()>1e-12 else None,excess_mse_vs_zero=sse/len(y)-np.mean(y*y)))
  for L in [40,20,60]:
   W=draws(ys,L,np.random.default_rng([20261226,i,L]))
   boot=W@dif/len(d);lo,hi=ci(boot);la,ua=ci(boot,9)
   for j,(a,b) in enumerate(compare):
    C.append([t,h,L,a,b,dif[:,j].mean(),lo[j],hi[j],la[j],ua[j],100*(np.sqrt(loss[a].sum()/loss[b].sum())-1)])
   for label,models in [('annual9',names),('quarterly5',['Zero','Ridge_Q','Exp_Q','Orig_Q','EN_Q'])]:
    for v in mcs(loss[models].to_numpy(),models,W):
     sets.append([t,h,L,label,*v,v[-1]>=.05])
   del W
 save(pd.DataFrame(C,columns=['ticker','horizon','block','model','reference','delta_mse','lo','hi','lo9','hi9','rmse_change_pct']),'paired')
 save(pd.DataFrame(sets,columns=['ticker','horizon','block','set','model','k','TR','raw_p','p','kept']),'mcs')
 save(pd.DataFrame(summary),'metrics')
```

## phase2/fit.py

```python
"""Purged expanding-window replay and quarterly sensitivity."""
import os
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']: os.environ[k]='1'
import pandas as pd,numpy as np,xgboost as xb, sklearn, warnings,zipfile,itertools,sys,hashlib,json
from sklearn.linear_model import enet_path, ElasticNet
from sklearn.exceptions import ConvergenceWarning
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
root=Path(__file__).resolve().parent
out=root/'results';out.mkdir(exist_ok=True)
files=['MASTER2027_Analysis_and_Figure_Data_20261109.zip','MASTER2027_Sensitivity_Audit.zip']
def read(i,f):
 with zipfile.ZipFile(root/'inputs'/files[i]) as z:
  a,=[n for n in z.namelist() if n.endswith('/'+f+'.csv')]
  return pd.read_csv(z.open(a))
def save(df,name):df.to_csv(out/(name+'.csv'),index=False)
old=list(itertools.product([2,3,4],[.03,.1],[1,5],[100,300]))
grid=old+list(itertools.product([1,2],[.005,.01,.03],[1,5],[1,5,20,50]))
ratios=[.25,.50,.75]
rgrid=np.logspace(6,-6,25)
alphas=np.logspace(0,-4,25)
enet=list(itertools.product(ratios,alphas))
linear=[(0.,a) for a in rgrid]+enet
levels=['vnindex','brent_lag1','usdvnd_lag1']
def xmodel(X,y,key):
 d,e,w,r=key
 return xb.train(dict(objective='reg:squarederror',eval_metric='rmse',tree_method='hist',seed=2026,nthread=1,subsample=.8,colsample_bytree=.8,reg_lambda=1,reg_alpha=0,max_depth=d,eta=e,min_child_weight=w),xb.DMatrix(X,label=y,nthread=1),num_boost_round=r)
def xtree(X,y,Z,keys):
 mat=xb.DMatrix(Z,nthread=1);answer={}
 for path in dict.fromkeys(k[:3] for k in keys):
  rounds=[k[3] for k in keys if k[:3]==path]
  mod=xmodel(X,y,(*path,max(rounds)))
  for r in rounds:answer[(*path,r)]=mod.predict(mat,iteration_range=(0,r)).astype(float)
 return np.column_stack([answer[k] for k in keys])
def lin(X,y,Z):
 s=X.std(0);s[s==0]=1; u=X.mean(0);X=np.asfortranarray((X-u)/s);Z=(Z-u)/s
 m=y.mean();v=y.std();y=(y-m)/v
 U,S,V=np.linalg.svd(X,full_matrices=False)
 paths=[V.T@((S[:,None]/(S[:,None]**2+len(y)*rgrid))*(U.T@y)[:,None])]
 for ratio in ratios:
  with warnings.catch_warnings():
   warnings.simplefilter('error',ConvergenceWarning)
   a,c,g=enet_path(X,y,l1_ratio=ratio,alphas=alphas,precompute=np.ascontiguousarray(X.T@X),Xy=X.T@y,max_iter=1000000,tol=1e-9)
  assert np.allclose(a,alphas)
  paths.append(c)
 return m+v*(Z@np.column_stack(paths))
def fit(args):
 t,h,d=args
 d=d.sort_values('date').reset_index(drop=True)
 d=d[(d.date>='2017-01-01')&(d.target_date<='2026-08-31')].reset_index(drop=True)
 X=d.iloc[:,4:].values;y=d.y.values;date=d.date.values;target=d.target_date.values
 assert X.shape[1]==31 and np.isfinite(X).all()
 years=d.date.str[:4].astype(int).values
 # The fitted model for a validation year is invariant to the outer cutoff.
 # Cache all candidate predictions, then truncate to matured validation labels.
 cv=np.full((len(d),len(grid)+len(linear)),np.nan)
 inner=[];logs=[];frames=[];scores=[]
 for yr in range(2019,2027):
  val=years==yr
  tr=target<date[val][0]
  assert max(target[tr])<min(date[val])
  print("cv",t,h,yr,flush=True)
  cv[val]=np.column_stack([xtree(X[tr],y[tr],X[val],grid),lin(X[tr],y[tr],X[val])])
 for yr in range(2020,2027):
  for q in range(1,5):
   co=f'{yr}-{q*3-2:02d}-01';end=f'{yr}-{q*3:02d}-31'
   test=(date>=co)&(date<=end)
   if not test.any():continue
   tr=target<co; va=tr&(years>=2019)
   assert target[tr].max()<co<=date[test].min()
   for vy in sorted(set(years[va])):
    mask=va&(years==vy); it=target<date[mask].min()
    inner.append([t,h,co,vy,it.sum(),target[it].max(),mask.sum(),date[mask].min(),date[mask].max(),target[mask].max()])
   rm=np.sqrt(((cv[va]-y[va,None])**2).mean(0))
   assert np.isfinite(rm).all()
   def tree_best(n):return min(range(n),key=lambda i:(rm[i],grid[i][0],grid[i][3],grid[i][1],grid[i][2]))
   def reg_best(start,n):
    ix=np.arange(start,start+n);best=ix[np.isclose(rm[ix],rm[ix].min(),rtol=1e-12,atol=0)]
    return min(best,key=lambda i:(-linear[i-72][1],abs(linear[i-72][0]-.5),linear[i-72][0]))
   cur=dict(Orig=tree_best(24),Exp=tree_best(72),Ridge=reg_best(72,25),EN=reg_best(97,75))
   if q==1: jan=cur.copy()
   scores.append([t,h,co,*rm])
   chosen=list(dict.fromkeys([grid[i] for i in list(cur.values())+list(jan.values()) if i<72]))
   xp=xtree(X[tr],y[tr],X[test],chosen)
   if q==1:lp=cv[test,72:]
   else:lp=lin(X[tr],y[tr],X[test])
   tab=d.loc[test,['ticker','date','target_date','y']].copy()
   tab['horizon']=h;tab['year']=yr;tab['q']=q;tab['meanQ']=y[tr].mean()
   for name,i in cur.items():
    tab[name+'_A']=cv[test,jan[name]]
    for tag,idx in [('Q',i),('F',jan[name])]:
     tab[name+'_'+tag]=xp[:,chosen.index(grid[idx])] if idx<72 else lp[:,idx-72]
    if q==1:assert np.max(np.abs(tab[name+'_A']-tab[name+'_Q']))<1e-12
    if name=='EN':
     mix,alpha=linear[i-72];s=X[tr].std(0);s[s==0]=1;u=X[tr].mean(0)
     mm=y[tr].mean();sd=y[tr].std()
     ref=ElasticNet(alpha=alpha,l1_ratio=mix,fit_intercept=False,tol=1e-10,max_iter=1000000,precompute=True).fit((X[tr]-u)/s,(y[tr]-mm)/sd)
     err=np.max(np.abs(mm+sd*ref.predict((X[test]-u)/s)-tab.EN_Q))
     assert err<1e-6,err
    logs.append(dict(ticker=t,horizon=h,year=yr,q=q,cutoff=co,model=name,n_train=tr.sum(),purged=((date<co)&~tr).sum(),last_mature=target[tr].max(),n_val=va.sum(),n_test=test.sum(),first=date[test].min(),last=date[test].max(),index=i,params=str(grid[i]) if i<72 else str(tuple(map(float,linear[i-72]))),cv_rmse=rm[i],jan_index=jan[name],enet_check=err if name=='EN' else None))
   frames.append(tab)

 print('finished',t,h,flush=True)
 return pd.concat(frames),logs,inner,scores
if __name__=='__main__':
 assert xb.__version__=='3.2.0'
 jobs=[(t,h,d) for h in (20,5,1) for t,d in read(0,'model_ready_h'+str(h)).groupby('ticker')]
 with ProcessPoolExecutor(max_workers=9) as pool:res=list(pool.map(fit,jobs))
 w=pd.concat([r[0] for r in res],ignore_index=True)
 log=pd.DataFrame(sum([r[1] for r in res],[]))
 save(log,'parameters')
 save(pd.DataFrame(sum([r[2] for r in res],[]),columns=['ticker','horizon','cutoff','valid_year','n_fit','last_label_fit','n_valid','first_validation','last_validation','last_label_valid']),'inner')
 save(pd.DataFrame(sum([r[3] for r in res],[]),columns=['ticker','horizon','cutoff']+['id'+str(i) for i in range(172)]),'cv')
 base=pd.concat([read(0,'predictions_8_models'),read(1,'sensitivity_predictions')])
 keys=['ticker','horizon','date','target_date']
 wide=base.pivot(index=keys,columns='model',values='predicted').reset_index()
 wide['actual']=base[base.model=='Zero'].set_index(keys).actual.reindex(wide.set_index(keys).index).values
 w=w.merge(wide,on=keys,validate='1:1').sort_values(keys)
 assert len(w)==14871 and len(log)==4*9*27
 save(w,'predictions')
 err={i:float((w[i]-w[j]).abs().max()) for i,j in [('y','actual'),('Exp_A','Expanded31'),('Orig_A','XGBoost'),('Ridge_A','Ridge')]}
 print(err,flush=True)
 (out/'audit.json').write_text(json.dumps(dict(inputs={f:hashlib.sha256((root/'inputs'/f).read_bytes()).hexdigest() for f in files},versions=[np.__version__,pd.__version__,sklearn.__version__,xb.__version__],max_error=err,keys=len(w),splits=len(log)//4,grid=grid+linear),indent=2))
 assert max(err.values())<1e-6
```

## phase2/refit_breakdown.py

```python
from fit import *
w=pd.read_csv(out/'predictions.csv')
rows=[]
for (t,h),x in w.groupby(['ticker','horizon']):
 for label,mask in [('full',x.year>=2020),('2020',x.year==2020),('2020Q2-Q4',(x.year==2020)&(x.q!=1)),('all_ex_Q1',x.q!=1),('2021+',x.year>2020),('2022+',x.year>2021)]:
  d=x[mask]
  for m in ['Orig','Exp','Ridge','EN']:
   a,b,c=[(d[m+'_'+k]-d.y).pow(2).mean() for k in 'AFQ']
   rows.append(dict(ticker=t,horizon=h,period=label,model=m,n=len(d),annual=np.sqrt(a),fixed=np.sqrt(b),retuned=np.sqrt(c),
    fixed_vs_annual_pct=100*(np.sqrt(b/a)-1),retuned_vs_annual_pct=100*(np.sqrt(c/a)-1),
    mse_refit=b-a,mse_retune=c-b,mse_total=c-a))
save(pd.DataFrame(rows),'refit_breakdown')
```

## phase2/stress.py

```python
from fit import *
d=read(0,'model_ready_h20')
params=read(1,'selected_parameters').query('fold==2020 and model=="Expanded31" and horizon==20').set_index('ticker')
rows=[];rows2=[]
for t,g in d.groupby('ticker'):
 g=g.sort_values('date');f=list(g.columns[4:]);v=params.loc[t]
 tr=g[g.target_date<'2020-01-01'];te=g[g.date.str.startswith('2020')]
 for label,sub in [('train',tr),('2019val',tr[tr.date.str.startswith('2019')]),('2020',te),('2021',g[g.date.str.startswith('2021')])]:
  rows2.append(dict(ticker=t,period=label,n=len(sub),vnindex_corr_y=sub.vnindex.corr(sub.y),y_sd=sub.y.std(),y_mean=sub.y.mean()))
 for seed in range(2026,2036):
  for k,drop in [('full',[]),('no_VN',['vnindex']),('no_Brent',['brent_lag1']),('no_levels',levels)]:
   cols=[c for c in f if c not in drop]
   m=xb.train(dict(objective='reg:squarederror',eval_metric='rmse',tree_method='hist',seed=seed,nthread=1,subsample=.8,colsample_bytree=.8,reg_lambda=1,reg_alpha=0,max_depth=int(v.depth),eta=float(v.eta),min_child_weight=int(v.min_child_weight)),xb.DMatrix(tr[cols].values,label=tr.y.values,nthread=1),num_boost_round=int(v.rounds))
   y=te.y.values;pred=m.predict(xb.DMatrix(te[cols].values,nthread=1))
   rows.append(dict(ticker=t,seed=seed,scenario=k,rmse=np.sqrt(np.mean((pred-y)**2))))
save(pd.DataFrame(rows),'seed2020')
save(pd.DataFrame(rows2),'context2020')
print(pd.DataFrame(rows2))
```

## phase2/summary_tables.py

```python
from pathlib import Path
import pandas as pd
out=Path(__file__).resolve().parent/'results'
def r(n):return pd.read_csv(out/(n+'.csv'))
P=r('paired').query('block==40')
S=r('metrics')
M=r('mcs')
K=['ticker','horizon']
models=['EN_A','EN_Q','Exp_A','Exp_F','Exp_Q','Orig_A','Orig_Q','Ridge_A','Ridge_Q']
x=S.query('period=="full"').pivot(index=K,columns='model',values='gain_pct')
print('Gain relative to zero, percent')
print(x[models].round(4).to_string())
print('Annual winners incl EN')
print(x[['Zero','AR1','HistoricalMean','RWDrift','DynReg-ARMA','Lasso','Ridge_A','Exp_A','EN_A']].idxmax(axis=1))
print('Quarterly minus annual percent RMSE')
print(P[P.model.str[:2]==P.reference.str[:2]].pivot(index=K,columns=['model','reference'],values='rmse_change_pct').round(3).to_string())
print('Adjusted MSE differences')
print(P[(P.lo9>0)|(P.hi9<0)][K+['model','reference','lo9','hi9']].to_string(index=False))
print('MCS')
print(M.groupby(['set','model','block']).kept.sum().unstack().to_string())
print('H20 RMSE')
print(S.query('horizon==20 and period in ["full","2020","2021","2020Q1","2020Q2","2020Q3","2020Q4","2022+"] and ticker!="GAS"').pivot(index=['ticker','period'],columns='model',values='rmse')[['Zero','Exp_A','Exp_Q','Exp_F','Ridge_A','Ridge_Q','EN_A','EN_Q','Orig_Q']].round(6).to_string())
print('2020 parameters')
print(r('parameters').query('year==2020 and horizon==20 and model=="Exp"')[['ticker','q','params','cv_rmse']])
print('Annual-EN effects')
print(P.query('model=="EN_A" and reference=="Zero"')[K+['lo','hi','rmse_change_pct']])
```

## phase2/transfer.py

```python
from fit import *
d=read(0,'model_ready_h20')
params=read(1,'selected_parameters').query('fold==2020 and model=="Expanded31" and horizon==20').set_index('ticker')
rows=[]
for t,g in d.groupby('ticker'):
 g=g.sort_values('date');cols=list(g.columns[4:]);v=params.loc[t]
 for year in (2019,2020):
  te=g[g.date.str.startswith(str(year))]
  if year==2019:te=te[te.target_date<'2020-01-01']
  tr=g[g.target_date<te.date.min()]
  keys=[(int(v.depth),v.eta,int(v.min_child_weight),k) for k in (1,5,20,50,100)]
  P=xtree(tr[cols].values,tr.y.values,te[cols].values,keys)
  y=te.y.values
  for k,p in zip(keys,P.T):
   rmse=np.sqrt(np.mean((p-y)**2));baseline=np.sqrt(np.mean(y*y))
   if year==2019 and k[3]==int(v.rounds):assert abs(v.inner_rmse-rmse)<1e-12
   rows.append(dict(ticker=t,year=year,n=len(te),rounds=k[-1],chosen=k[3]==int(v.rounds),regular_grid_candidate=k in grid,rmse=rmse,zero=baseline,gain_pct=100*(1-rmse/baseline),correlation=np.corrcoef(p,y)[0,1] if p.std()>1e-10 else None,pred_sd=p.std()))
save(pd.DataFrame(rows),'transfer20')
```

## verify_release.py

```python
"""Check reported counts and reconstruct Table V without market data."""
import csv
import json
import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if not __debug__:
    raise SystemExit("Use python without -O so all checks run.")

def rows(folder, name, **selectors):
    with (ROOT / folder / (name + ".csv")).open(encoding="utf-8-sig", newline="") as handle:
        return [r for r in csv.DictReader(handle)
                if all(r[k] == str(v) for k, v in selectors.items())]

def cell(r):
    return r['ticker'], int(r['horizon'])

def key(r):
    return cell(r), r['model']

checksums = ROOT / 'SHA256SUMS'
if checksums.exists():
    for line in checksums.read_text().splitlines():
        digest, name = line.split('  ', 1)
        data = (ROOT / name).read_bytes().replace(b'\r\n', b'\n')
        assert hashlib.sha256(data).hexdigest() == digest, name
    print("Release checksums OK (LF-normalized files)")

annual, first, second = 'annual/audit', 'phase1/results', 'phase2/results'
outer, inner = rows(annual,'outer_split_audit'), rows(annual,'inner_split_audit')
assert (len(outer),len(inner)) == (63,252)
assert all(r['train_target_last'] < r['cutoff'] <= r['test_first'] for r in outer)
assert all(r['train_target_last'] < r['validation_first'] for r in inner)
assert sum(int(r['n_test']) for r in outer) == 14871
audit = rows(annual,'reproduction_audit')
assert len(audit) == 63 and all(r['old_cv_matches']=='True' and float(r['old_refit_max_abs']) < 1e-6 for r in audit)
params = rows(second,'parameters')
qinner = rows(second,'inner')
assert len(params)==972 and len(qinner)==1125
assert all(r['last_mature'] < r['cutoff'] <= r['first'] for r in params)
assert all(r['last_label_fit'] < r['first_validation'] and r['last_label_valid'] < r['cutoff'] for r in qinner)
splits = {(cell(r),r['cutoff']):r for r in params if r['model']=='Exp'}
assert len(splits)==243 and sum(int(r['n_test']) for r in splits.values())==14871
for r in outer:
    q = splits[cell(r),r['cutoff']]
    assert r['train_target_last']==q['last_mature'] and r['n_train']==q['n_train']
a,b=[json.loads((ROOT / folder / 'audit.json').read_text()) for folder in (first,second)]
assert a['sha256']==b['inputs'] and a['n_keys']==b['keys']==14871
print("Annual and quarterly split boundaries OK. 14,871 targets in each design.")
for grid,tree,n in [('original','XGBoost',3),('expanded','Expanded31',9)]:
    data=rows(first,'MCS',block=40,pooled=False,grid=grid)
    assert len(data)==72
    for model,expected in [('Zero',9),(tree,n)]:
        kept=[r for r in data if r['model']==model and float(r['mcs_p'])>=.05]
        assert len(kept)==expected
        print(grid,model,'retained in',len(kept),'of 9 cells')
assert len(rows(second,'mcs',block=40,set='annual9',model='Zero',kept=True))==9
for design,n in [('A',1),('F',3),('Q',0)]:
    for tree,count in [('Orig',7),('Exp',n)]:
        pairs=rows(second,'paired',block=40,model=tree+'_'+design,reference='Ridge_'+design)
        wins=[cell(r) for r in pairs if float(r['lo9'])>0]
        assert len(pairs)==9 and len(wins)==count
        if design=='A' and tree=='Exp':
            assert wins==[('PVS',20)]
        print(design,tree,'adjusted intervals favoring Ridge',len(wins))
data=rows(first,'forecast')
leaders=[r for r in data if r['best']=='True' and r['model']!='Zero']
assert len(leaders)==7 and round(max(float(r['gain_pct']) for r in leaders),2)==0.24
assert all(float(r['delta_MSE_lo']) <= 0 <= float(r['delta_MSE_hi']) for r in leaders)
assert sum(float(r['delta_DA'])>0 for r in leaders)==1
assert not any(float(r['delta_DA_lo63'])>0 for r in data if r['model']!='Zero')
tail=[r for r in data if float(r['delta_tail_hi63'])<0]
assert len(tail)==6 and {cell(r) for r in tail}=={('PVD',1),('PVD',5)}
growth={key(r):float(r['delta']) for r in rows(first,'compound_10bp')}
assert all(growth[key(r)]<0 for r in leaders)
en,=rows(second,'en_supplement',ticker='GAS',horizon=20,model='EN_A')
assert [round(float(en[x])*100,2) for x in ('CAGR_10bp','buy_hold_10bp','CAGR_diff_lo1','CAGR_diff_hi1')]==[8.80,5.59,-5.09,11.49]
period,=rows(first,'period_contrast',ticker='PVS',horizon=20,first='Expanded31',second='Ridge')
assert round(float(period['early_share'])*100,1)==96.3
print("Forecast, downside error, timing and cost checks OK.")
rmse={key(r):float(r['rmse']) for r in rows(second,'metrics',period='full')}
cells=sorted({cell(r) for r in data})
assert len(cells)==9
assert all(rmse[c,'Exp_F']>rmse[c,'Exp_A'] for c in cells)
assert [c for c in cells if rmse[c,'Exp_Q']<rmse[c,'Exp_A']]==[('PVD',20),('PVS',20)]
assert [c for c in cells if rmse[c,'EN_A']<min(float(r['rmse']) for r in data if cell(r)==c)]==[('GAS',20)]
cols=['Exp_A','Exp_F','Exp_Q','EN_A','EN_Q']
print("Table V. RMSE")
print("Stock/h",*cols,sep='\t')
for c in cells:
    print('%s/%d'%c,*['%.5f'%rmse[c,m] for m in cols],sep='\t')
```
