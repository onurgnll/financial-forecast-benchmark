"""Klasik makine öğrenmesi modelleri (scikit-learn / XGBoost).

Zaman serisi, son `window` gözlemin girdi olduğu bir gözetimli regresyon problemine
çevrilir (gecikmeli öznitelikler / lag features). Bkz. features.WindowedTarget.
"""
from __future__ import annotations

import numpy as np

from .features import WindowedTarget


def _build(name: str, seed: int, **p):
    if name == "linear":
        from sklearn.linear_model import Ridge
        return Ridge(alpha=p.get("alpha", 1.0))
    if name == "knn":
        from sklearn.neighbors import KNeighborsRegressor
        return KNeighborsRegressor(n_neighbors=p.get("k", 10), weights="distance")
    if name == "svr":
        from sklearn.svm import SVR
        return SVR(C=p.get("C", 1.0), epsilon=p.get("epsilon", 0.1), kernel="rbf", gamma="scale")
    if name == "rf":
        from sklearn.ensemble import RandomForestRegressor
        return RandomForestRegressor(n_estimators=p.get("n_estimators", 300), max_depth=p.get("max_depth", 8),
                                     min_samples_leaf=5, n_jobs=-1, random_state=seed)
    if name == "gbr":
        from sklearn.ensemble import HistGradientBoostingRegressor
        return HistGradientBoostingRegressor(max_iter=p.get("n_estimators", 300), learning_rate=p.get("lr", 0.05),
                                             max_depth=p.get("max_depth", 4), random_state=seed)
    if name == "xgb":
        from xgboost import XGBRegressor
        return XGBRegressor(n_estimators=p.get("n_estimators", 400), learning_rate=p.get("lr", 0.03),
                            max_depth=p.get("max_depth", 4), subsample=0.8, colsample_bytree=0.8,
                            reg_lambda=1.0, random_state=seed, n_jobs=-1, verbosity=0)
    raise ValueError(name)


def run_ml(model_name: str, y, n_test, horizon, window=20, target="return", seed=42, **params):
    wt = WindowedTarget(y, n_test, window, target)
    X, t = wt.train_xy()
    model = _build(model_name, seed, **params)
    model.fit(X, t)
    test = wt.to_price_test(model.predict(wt.test_x()))
    fut = wt.recursive_future(model.predict, horizon)
    info = {"eğitim örneği": int(len(X)), "pencere": window, "hedef": target}
    if hasattr(model, "feature_importances_"):
        info["öznitelik önemi"] = {f"lag_{window - i}": float(v) for i, v in enumerate(model.feature_importances_)}
    elif hasattr(model, "coef_"):
        info["öznitelik önemi"] = {f"lag_{window - i}": float(abs(v)) for i, v in enumerate(np.ravel(model.coef_))}
    return {"test_pred": test, "future_pred": fut, "info": info}
