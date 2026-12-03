import torch
from torch import nn
from torch.utils.data  import DataLoader,TensorDataset
from sklearn.preprocessing import StandardScaler
import pandas as pd
import numpy as  np
import random

seed = 0
random.seed(seed)
np.random.seed(seed)
torch.manual_seed(seed)

val_data=pd.read_csv(r"C:\Users\Admin\Desktop\data\val.csv")
train_data=pd.read_csv(r"C:\Users\Admin\Desktop\data\train.csv")







features=["log_return_1h", "oc_return", "hl_range", "upper_wick", "lower_wick",
            "RSI_14", "MACD_pct", "MACD_signal_pct", 
            "historical_volatility_20", "minute_volatility", ]
label=["future_return_1h"]
train_data = train_data.dropna(subset=features + label).reset_index(drop=True)
val_data = val_data.dropna(subset=features + label).reset_index(drop=True)
y_val_raw = val_data[label].values.copy()   # put this BEFORE the clipping lines
train_clip_x_low=train_data[features].quantile(0.01)
train_clip_x_high=train_data[features].quantile(0.99)
train_clip_y_low=train_data[label].quantile(0.01)
train_clip_y_high=train_data[label].quantile(0.99)

train_data[features]=train_data[features].clip(train_clip_x_low,train_clip_x_high,axis=1)
train_data[label]=train_data[label].clip(train_clip_y_low,train_clip_y_high,axis=1)
val_data[features]=val_data[features].clip(train_clip_x_low,train_clip_x_high,axis=1)



scaler = StandardScaler().fit(train_data[features])
y_scaler = StandardScaler().fit(train_data[label])
X_train, y_train = train_data[features], train_data[label]

X_val=torch.tensor(scaler.transform(val_data[features]),dtype=torch.float32)
Y_val=torch.tensor(y_scaler.transform(val_data[label]),dtype=torch.float32)
X=torch.tensor(scaler.transform(X_train),dtype=torch.float32)
Y=torch.tensor(y_scaler.transform(y_train),dtype=torch.float32)
train_loader = DataLoader(TensorDataset(X, Y), batch_size=256, shuffle=True)

epsilon = 0.0005 / y_scaler.scale_[0]

def loss_fxn(pred, target):
    error = torch.abs(pred - target)

    loss = 0.001* error**2 + torch.relu(error - epsilon)**2

    return loss.mean()

class ReturnCalculator(nn.Module):
    def __init__(self,n_fea=len(features)):
        super().__init__()
        self.l1=nn.Linear(n_fea,1)

    def forward(self,x):
        return self.l1(x)
    

model=ReturnCalculator()


optim_fxn=torch.optim.AdamW(model.parameters(),lr=0.001)

nb_epochs=100


baseline = loss_fxn(Y.mean().expand_as(Y_val), Y_val)
print(f"baseline loss = {baseline.item():.3e}")


for epoch in range(nb_epochs):
    model.train()
    for batch_X, batch_Y in train_loader:
        output = model(batch_X)
        loss = loss_fxn(output, batch_Y)
        optim_fxn.zero_grad()
        loss.backward()
        optim_fxn.step()
        
    

    
    model.eval()
    with torch.no_grad():
        pred = model(X_val)
        val_mse=loss_fxn(pred, Y_val)
        pred=pred.numpy().ravel()
    y_raw = y_val_raw.ravel()

ic = np.corrcoef(pred, y_raw)[0, 1]                      # baseline: 0
dir_acc = (np.sign(pred) == np.sign(y_raw)).mean()       # baseline: ~0.5
pnl = (np.sign(pred) * y_raw).mean()                     # avg return per trade, baseline: 0
print(f"IC={ic:.4f}  dir_acc={dir_acc:.4f}  avg_pnl={pnl:.6f}")
print(f"val_mse={val_mse:.3e}")
