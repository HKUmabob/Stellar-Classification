import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    classification_report,
    precision_recall_curve,
)
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier


def extract_flux_features(df: pd.DataFrame) -> pd.DataFrame:
  arr = df.to_numpy(dtype=np.float32)

  # Detrend each light curve using a rolling median window
  s = pd.DataFrame(arr)
  smooth = s.rolling(window=31, center=True, min_periods=1).median().to_numpy()
  resid = arr - smooth

  med = np.nanmedian(resid, axis=1, keepdims=True)
  mad = np.nanmedian(np.abs(resid - med), axis=1, keepdims=True) + 1e-6
  norm_resid = (resid - med) / (1.4826 * mad)

  # Rolling dip depth on normalized residuals
  roll_min_15 = (
      pd.DataFrame(norm_resid)
      .rolling(window=15, center=True, min_periods=1)
      .min()
      .to_numpy()
  )

  # Dominant FFT magnitude features (excluding DC component)
  fft_mag = np.abs(np.fft.rfft(np.nan_to_num(norm_resid, nan=0.0), axis=1))[:, 1:]
  top_fft = np.sort(fft_mag, axis=1)[:, -5:]

  feats = {
      "resid_std": np.nanstd(resid, axis=1),
      "resid_min": np.nanmin(resid, axis=1),
      "resid_q01": np.nanpercentile(resid, 1, axis=1),
      "resid_q05": np.nanpercentile(resid, 5, axis=1),
      "resid_q95": np.nanpercentile(resid, 95, axis=1),
      "norm_min": np.nanmin(norm_resid, axis=1),
      "norm_q01": np.nanpercentile(norm_resid, 1, axis=1),
      "frac_below_3sigma": np.mean(norm_resid < -3.0, axis=1),
      "frac_below_5sigma": np.mean(norm_resid < -5.0, axis=1),
      "roll15_min": np.nanmin(roll_min_15, axis=1),
      "roll15_q01": np.nanpercentile(roll_min_15, 1, axis=1),
      "fft_max": np.max(fft_mag, axis=1),
      "fft_mean": np.mean(fft_mag, axis=1),
  }
  for i in range(top_fft.shape[1]):
    feats[f"top_fft_{i+1}"] = top_fft[:, i]

  return pd.DataFrame(feats, index=df.index)



training_data = pd.read_csv("./data/exoTrain.csv")
testing_data = pd.read_csv("./data/exoTest.csv")

Y_train = training_data.loc[:,"LABEL"]
X_train = training_data.drop(columns="LABEL")

Y_test = testing_data.loc[:,"LABEL"]
X_test = testing_data.drop(columns="LABEL")

from sklearn.preprocessing import LabelEncoder
lc = LabelEncoder()
Y_train = lc.fit_transform(Y_train)
Y_test = lc.transform(Y_test)



X_tr_feat = extract_flux_features(X_train)
X_te_feat = extract_flux_features(X_test)

X_sub, X_val, y_sub, y_val = train_test_split(
    X_tr_feat, Y_train, test_size=0.2, stratify=Y_train, random_state=42
)

model = XGBClassifier(
    n_estimators=1000,
    learning_rate=0.03,
    max_depth=4,
    min_child_weight=5,
    subsample=0.8,
    colsample_bytree=0.7,
    reg_lambda=2.0,
    scale_pos_weight=20.0,
    eval_metric="aucpr",
    early_stopping_rounds=50,
    random_state=42,
    n_jobs=-1,
)

model.fit(X_sub, y_sub, eval_set=[(X_val, y_val)], verbose=False)

val_probs = model.predict_proba(X_val)[:, 1]
precisions, recalls, thresholds = precision_recall_curve(y_val, val_probs)
f1_scores = 2 * (precisions[:-1] * recalls[:-1]) / (precisions[:-1] + recalls[:-1] + 1e-8)
best_thresh = thresholds[np.argmax(f1_scores)] if len(thresholds) > 0 else 0.5

test_probs = model.predict_proba(X_te_feat)[:, 1]
test_preds = (test_probs >= best_thresh).astype(int)

print(f"Test PR-AUC: {average_precision_score(Y_test, test_probs):.4f}")
print(f"Best Val F1 Threshold: {best_thresh:.3f}")
print(classification_report(Y_test, test_preds, digits=4))