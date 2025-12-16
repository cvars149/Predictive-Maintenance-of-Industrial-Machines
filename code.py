import numpy as np
import pandas as pd
import scipy.io
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression, Lasso, Ridge, ElasticNet
from sklearn.ensemble import IsolationForest
from sklearn.metrics import mean_squared_error, r2_score

def load_raceways(mat_path='algae.mat'):
    mat = scipy.io.loadmat(mat_path, squeeze_me=True, struct_as_record=False)
    algae = mat.get('algae')
    if algae is None:
        raise RuntimeError("algae struct missing in MAT file")
    return algae.flatten()

def simple_extract(rw):
    vars_ = [
        'irradiance','temperature','pH','oxygen','DIC',
        'nitrate','phosphate','chlorophyll_a','density',
        'salinity','PAM0','PAM8','PAM16'
    ]
    lengths = [len(getattr(rw, v).data.flatten()) for v in vars_]
    m = min(lengths)
    data = {v: getattr(rw, v).data.flatten()[:m] for v in vars_}
    data['time'] = getattr(rw, 'pH').time_num.flatten()[:m]
    return pd.DataFrame(data)

def main():
    # Load and build dataset
    raceways = load_raceways('algae.mat')
    df = pd.concat([simple_extract(rw) for rw in raceways], ignore_index=True).dropna()

    target = 'chlorophyll_a'
    features = [c for c in df.columns if c not in (target, 'time')]
    X = df[features]
    y = df[target]

    scaler = StandardScaler()
    Xs = scaler.fit_transform(X)

    # keep time aligned
    idx = np.arange(len(df))
    train_idx, test_idx = train_test_split(idx, test_size=0.2, random_state=42)
    X_train, X_test = Xs[train_idx], Xs[test_idx]
    y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
    time_train = df['time'].values[train_idx]
    time_test  = df['time'].values[test_idx]

    # --- Supervised regression & residual anomalies ---
    print("=== Supervised Regression Results ===")
    lr = LinearRegression().fit(X_train, y_train)
    models = {
        "Linear":    lr,
        "Lasso":     GridSearchCV(Lasso(max_iter=5000),
                                  {'alpha':[0.001,0.01,0.1,1,10]},
                                  cv=5, scoring='neg_mean_squared_error').fit(X_train,y_train).best_estimator_,
        "Ridge":     GridSearchCV(Ridge(max_iter=5000),
                                  {'alpha':[0.001,0.01,0.1,1,10]},
                                  cv=5, scoring='neg_mean_squared_error').fit(X_train,y_train).best_estimator_,
        "ElasticNet":GridSearchCV(ElasticNet(max_iter=5000),
                                  {'alpha':[0.001,0.01,0.1,1],
                                   'l1_ratio':[0.1,0.3,0.5,0.7]},
                                  cv=5, scoring='neg_mean_squared_error').fit(X_train,y_train).best_estimator_
    }
    scores = {}
    for name, model in models.items():
        preds = model.predict(X_test)
        r2 = r2_score(y_test, preds)
        scores[name] = r2
        print(f"{name:10s}  R²={r2:.4f}  MSE={mean_squared_error(y_test,preds):.4f}")

    best_name = max(scores, key=scores.get)
    best_model = models[best_name]
    print(f"\n>>> Best model: {best_name} <<<\n")

    # compute residuals
    y_train_pred = best_model.predict(X_train)
    y_test_pred  = best_model.predict(X_test)
    resid_train  = np.abs(y_train.values - y_train_pred)
    resid_test   = np.abs(y_test.values  - y_test_pred)

    # top 5% anomalies
    k_train = max(1, int(0.05 * len(resid_train)))
    k_test  = max(1, int(0.05 * len(resid_test)))
    sup_anom_train = set(train_idx[np.argsort(resid_train)[-k_train:]])
    sup_anom_test  = set(test_idx [np.argsort(resid_test) [-k_test:]])
    sup_anom_idx   = sup_anom_train.union(sup_anom_test)

    # plot residuals
    plt.figure(figsize=(14,6))
    plt.scatter(time_train, resid_train, alpha=0.4, label='Train Residuals')
    plt.scatter(time_test,  resid_test,  alpha=0.4, label='Test Residuals')
    plt.scatter(df['time'].values[list(sup_anom_idx)],
                np.abs(df[target].values[list(sup_anom_idx)] -
                       best_model.predict(Xs[list(sup_anom_idx)])),
                color='red', label='Supervised Top 5%')
    plt.xlabel('Time')
    plt.ylabel('Absolute Residual')
    plt.title('Residuals vs Time — Supervised Anomalies (5%)')
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()

    # --- Unsupervised IsolationForest anomalies ---
    print("=== Tuning IsolationForest ===")
    param_grid = {
        'contamination': [0.1, 0.15, 0.2],
        'n_estimators':  [500, 750, 1000],
        'max_samples':   ['auto', 0.75]
    }
    best_sep, best_params = -np.inf, None
    for cont in param_grid['contamination']:
        for n_est in param_grid['n_estimators']:
            for ms in param_grid['max_samples']:
                iso = IsolationForest(contamination=cont,
                                      n_estimators=n_est,
                                      max_samples=ms,
                                      random_state=42).fit(Xs)
                scores_if = iso.decision_function(Xs)
                labels_if = iso.predict(Xs)
                sep = scores_if[labels_if==1].mean() - scores_if[labels_if==-1].mean()
                if sep > best_sep:
                    best_sep, best_params = sep, {'contamination':cont,'n_estimators':n_est,'max_samples':ms}
    print("Best IF params:", best_params, "separation=", best_sep)

    iso_best = IsolationForest(**best_params, random_state=42).fit(Xs)
    df['unsup_anom'] = (iso_best.predict(Xs) == -1).astype(int)

    # composite abnormality
    Z = np.abs(scaler.transform(df[features]))
    df['composite_abn'] = Z.prod(axis=1)

    # print unsupervised anomaly details
    unsup_idx = set(df.index[df['unsup_anom']==1])
    print(f"\nDetected {len(unsup_idx)} unsupervised anomalies (IsolationForest)")

    # plot each feature with unsupervised anomalies highlighted
    sns.set(style="whitegrid")
    for var in features:
        plt.figure(figsize=(8,3))
        plt.plot(df['time'], df[var], linewidth=1)
        plt.scatter(df.loc[df['unsup_anom']==1,'time'],
                    df.loc[df['unsup_anom']==1,var],
                    color='red', s=10, label='IF anomaly')
        plt.title(f"{var} over time — IsolationForest anomalies")
        plt.xlabel('Time'); plt.ylabel(var)
        plt.legend(); plt.tight_layout(); plt.show()

    # --- Comparison of the two methods ---
    sup_set = sup_anom_idx
    unsup_set = unsup_idx
    intersection = sup_set & unsup_set
    union = sup_set | unsup_set

    print("\n=== Comparison of Anomaly Methods ===")
    print(f"Supervised anomalies:   {len(sup_set)} points")
    print(f"Unsupervised anomalies: {len(unsup_set)} points")
    print(f"Intersection:           {len(intersection)} points")
    if len(union)>0:
        jaccard = len(intersection)/len(union)
        print(f"Jaccard similarity:     {jaccard:.3f}")
    else:
        print("No anomalies detected by either method.")
    print("\nSample overlapping times:", sorted(df['time'].values[list(intersection)])[:10])
    overlap_times = sorted(df['time'].values[list(intersection)])

    overlap_times = [int(t) for t in overlap_times]
    print(overlap_times)

# type: ignore
if __name__ == '__main__':
    main()
