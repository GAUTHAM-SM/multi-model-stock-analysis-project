
import pandas as pd
import numpy as np
import random
import xgboost as xgb
from sklearn.linear_model import Ridge,Lasso
from sklearn.metrics import mean_squared_error 
from sklearn.preprocessing import StandardScaler


seed = 0
random.seed(seed)
np.random.seed(seed)

# 1. Load data

val_data = pd.read_csv(
    r"C:\Users\Admin\Desktop\data\val.csv"
)

train_data = pd.read_csv(
    r"C:\Users\Admin\Desktop\data\train.csv"
)

# 2. Features and labels

features = [
    "log_return_1h",
    "oc_return",
    "hl_range",
    "upper_wick",
    "lower_wick",
    "RSI_14",
    "MACD_pct",
    "MACD_signal_pct",
    "historical_volatility_20",
    "minute_volatility"
]

label = ["future_return_1h"]

# 3. Handle missing values

train_data = train_data.dropna(
    subset=features + label
).reset_index(drop=True)

val_data = val_data.dropna(
    subset=features + label
).reset_index(drop=True)

# 4. Calculate clipping thresholds

train_clip_x_low = train_data[features].quantile(0.01)
train_clip_x_high = train_data[features].quantile(0.99)

train_clip_y_low = train_data[label].quantile(0.01)
train_clip_y_high = train_data[label].quantile(0.99)

# 5. Clip training data

train_data[features] = train_data[features].clip(
    train_clip_x_low,
    train_clip_x_high,
    axis=1
)

train_data[label] = train_data[label].clip(
    train_clip_y_low,
    train_clip_y_high,
    axis=1
)

# Clip validation features using training thresholds

val_data[features] = val_data[features].clip(
    train_clip_x_low,
    train_clip_x_high,
    axis=1
)

# 6. Separate inputs and targets

X_train = train_data[features].to_numpy()
Y_train = train_data[label].to_numpy().ravel()

X_val = val_data[features].to_numpy()
Y_val = val_data[label].to_numpy().ravel()

X_train=StandardScaler().fit_transform(X_train)
X_val=StandardScaler().fit_transform(X_val)



# 8. Baseline

baseline_pred = Y_train.mean()

baseline_loss = np.mean(
    (Y_val - baseline_pred)**2
)

print(f"baseline_loss={baseline_loss:.6e}")

# 9. Training
model=Ridge(alpha=1000)
model.fit(
    X_train,
    Y_train,
    
)

# 10. Prediction

pred = model.predict(X_val)

# 11. Evaluation

mse = mean_squared_error(Y_val, pred)

ic = np.corrcoef(pred, Y_val)[0, 1]

dir_acc = (np.sign(pred) == np.sign(Y_val)).mean()

pnl = (np.sign(pred) * Y_val).mean()

improvement = (1 - mse / baseline_loss) * 100

print(f"IC={ic:.4f}")
print(f"dir_acc={dir_acc:.4f}")
print(f"avg_pnl={pnl:.6f}")
print(f"val_mse={mse:.6e}")
print(f"MSE improvement={improvement:.4f}%")

