import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import math
from torch.utils.data import DataLoader, TensorDataset
import matplotlib.pyplot as plt


class spec_encoder(nn.Module):
    def __init__(self, d_model=256, max_freq=10000,dropout=0.1):
        super().__init__()
        self.d_model = d_model
        self.max_freq = max_freq
        
        self.value_endoer = nn.Linear(1, d_model//4)
        self.lat_encoder = nn.Linear(1, d_model//4)
        self.lon_encoder = nn.Linear(1, d_model//4)

        self.dropout = nn.Dropout(dropout)
        self.fusion= nn.Sequential(nn.Linear(d_model, d_model), nn.LayerNorm(d_model),nn.GELU(), nn.Dropout(dropout))
        # 5. 可选：最终的输出投影
        #self.output_proj = nn.Linear(d_model, d_model)

    
    def sincosencoding(self, x): #如果后续改为四维，年份和候，年份可以用nn.Linear、候用sincosencoding
        batch_size, seq_len, _ = x.size()
        d = self.d_model // 4
        pos = torch.zeros(batch_size, seq_len, d, device=x.device)
        x_pi = x * torch.pi
        for i in range(0,d,2):
            freq = self.max_freq ** (-2*i / d)
            angles = x_pi * freq
            pos[:, :, i] = torch.sin(angles.squeeze(-1))  # 偶数维度， .unsqueeze(-1)
            if i + 1 < d:
                pos[:, :, i + 1] = torch.cos(angles.squeeze(-1))  # 奇数维度， .unsqueeze(-1)
        return pos
    

    def forward(self, vals, lats, lons, times):
        vals_encoded = self.value_endoer(vals)
        lats_encoded = self.lat_encoder(lats)
        lons_encoded = self.lon_encoder(lons)
        
        time_norm = times / times.max() if times.max() > 0 else times
        times_encoded = self.sincosencoding(time_norm)

        combined = torch.cat([vals_encoded, lats_encoded, lons_encoded, times_encoded], dim=-1)
        fused = self.fusion(combined)
        return fused  #还可以做结合先验知识逐步修正预测


class transformer_3d(nn.Module):
    def __init__(self, d_model=256, nhead=8, num_layers=6, pred_window=10, dropout=0.1, device='cpu'):
        super().__init__()
        self.device = device

        self.encoder = spec_encoder(d_model=d_model, dropout=dropout)
        encoder_layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead, dim_feedforward=d_model*4, dropout=dropout,activation='gelu', batch_first=True)
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

        self.predictor = nn.Sequential(nn.Linear(d_model, d_model//2), nn.GELU(), nn.Dropout(dropout), nn.Linear(d_model//2, pred_window))
        self.output_proj = nn.Linear(d_model, pred_window)

    def forward(self, vals, lats, lons, times):
        x = self.encoder(vals, lats, lons, times)  
        x = self.transformer(x) 
        x = x[:,-1,:]
        x = self.predictor(x)
        return x.unsqueeze(-1)
    
class train:
    def __init__(self, model, learning_rate=1e-3, weight_decay=1e-5, device='cpu'):
        self.device = device
        self.model = model.to(device)

        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=learning_rate, weight_decay=weight_decay, betas=(0.9, 0.999))
        #学习率调度器
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(self.optimizer, T_max=100, eta_min=1e-6)
        self.criterion = nn.MSELoss()
         
         # 训练历史记录
        self.train_losses = []
        self.val_losses = []
        self.learning_rates = []

    def train_epoch(self, train_loader):
        self.model.train()
        toal_loss = 0
        num_batches = 0

        for batch_idx, (vals,lats,lons,times, targets) in enumerate(train_loader):
            vals, lats, lons, times, targets = vals.to(self.model.device), lats.to(self.model.device), lons.to(self.model.device), times.to(self.model.device), targets.to(self.model.device)

            self.optimizer.zero_grad()
            prediction = self.model(vals,lats, lons, times)
            loss = self.criterion(prediction, targets)
            loss.backward()
            #梯度裁剪
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            self.optimizer.step()

            toal_loss += loss.item()
            num_batches += 1

        # 可选：每 N 个 batch 打印一次
        if batch_idx % 10 == 0:
            print(f'  Batch {batch_idx}: loss = {loss.item():.6f}')
        
        avg_loss = toal_loss / num_batches

        return avg_loss
    
    def validate(self, val_loader):
        self.model.eval()
        toal_loss = 0
        num_batches = 0

        with torch.no_grad():
            for vals,lats,lons,times, targets in val_loader:
                vals, lats, lons, times, targets = vals.to(self.model.device), lats.to(self.model.device), lons.to(self.model.device), times.to(self.model.device), targets.to(self.model.device)

            
                prediction = self.model(vals,lats, lons, times)
                loss = self.criterion(prediction, targets)

                toal_loss += loss.item()
                num_batches += 1

        
        avg_loss = toal_loss / num_batches

        return avg_loss
    
    def train(self, train_loader, val_loader, num_epochs=10, save_best=True, early_stopping_patience=20):
        best_val_loss = float('inf')
        epochs_no_improve = 0

        for epochi in range(1, num_epochs+1):
            tarin_loss = self.train_epoch(train_loader)
            self.train_losses.append(tarin_loss)

            val_loss = self.validate(val_loader)
            self.val_losses.append(val_loss)

            current_lr = self.optimizer.param_groups[0]['lr']
            self.learning_rates.append(current_lr)
            self.scheduler.step()

            print(f'Epoch {epochi}: Train Loss = {tarin_loss:.6f}, Val Loss = {val_loss:.6f}, LR = {current_lr:.6e}')
            
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                epochs_no_improve = 0
                if save_best:
                    torch.save({'epoch':epochi,
                        'model_state':self.model.state_dict(), 
                        'optimizer_state':self.optimizer.state_dict(),
                        'train_loss':tarin_loss,
                        'val_loss':val_loss,},
                        'D:/yilw/pythonProject4/transformer3d_related/best_model0518.pth')#记得修改保存路径
            
            if epochs_no_improve >= early_stopping_patience:
                print(f'在 epoch{epochi} 停止.')
                break
        
        return self.train_losses, self.val_losses
    
    def plot_training(self):
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))

        epochs = range(1, len(self.train_losses) + 1)

        # 训练损失
        axes[0].plot(epochs, self.train_losses, 'b-', label='Train Loss', linewidth=1.5)
        axes[0].plot(epochs, self.val_losses, 'r-', label='Val Loss', linewidth=1.5)
        axes[0].set_xlabel('Epoch')
        axes[0].set_ylabel('Loss')
        axes[0].set_title('Training and Validation Loss')
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)
        
        # 对数尺度的损失
        axes[1].semilogy(epochs, self.train_losses, 'b-', label='Train Loss', linewidth=1.5)
        axes[1].semilogy(epochs, self.val_losses, 'r-', label='Val Loss', linewidth=1.5)
        axes[1].set_xlabel('Epoch')
        axes[1].set_ylabel('Loss (log scale)')
        axes[1].set_title('Loss Curve (Log Scale)')
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)
        
        # 学习率
        axes[2].plot(epochs, self.learning_rates, 'g-', linewidth=1.5)
        axes[2].set_xlabel('Epoch')
        axes[2].set_ylabel('Learning Rate')
        axes[2].set_title('Learning Rate Schedule')
        axes[2].set_yscale('log')
        axes[2].grid(True, alpha=0.3)

        plt.savefig('D:/yilw/pythonProject4/transformer3d_related/training_curves0518.jpg', dpi=300)#记得修改保存路径    

    
    def evaluate(self, test_load):
        self.model.eval()
        all_predictions = []
        targets_list = []

        with torch.no_grad():
            for vals,lats,lons,times, targets in test_load:
                vals, lats, lons, times, targets = vals.to(self.model.device), lats.to(self.model.device), lons.to(self.model.device), times.to(self.model.device), targets.to(self.model.device)

                prediction = self.model(vals,lats, lons, times)
                all_predictions.append(prediction.cpu().numpy())
                targets_list.append(targets.cpu().numpy())
            
        predictions = np.concatenate(all_predictions, axis=0)
        targets = np.concatenate(targets_list, axis=0)

        metric_results = {}
        metric_results['MSE'] = np.mean((predictions - targets) ** 2)
        metric_results['MAE'] = np.mean(np.abs(predictions - targets))
        metric_results['RMSE'] = np.sqrt(np.mean((predictions - targets) ** 2))

        return metric_results, predictions, targets
    
def prepare_dataload(data1, data2, val_split=0.2, batch_size=32):
    values_data, target_data = data1[:,:,:3000], data2[:,:,10:3000+10]
    #先运行随机生成的数组，在运行三维数组（需重改）
    lats, lons, times = np.arange(20,40.1, 0.25), np.arange(80,120.1, 0.25), np.arange(0,3285,1)
    n_samples = 3000

    train_data, val_data = values_data[:,:, n_samples*val_split:], values_data[:,:, :n_samples*val_split]

    train_dataset = TensorDataset(torch.FloatTensor(values_data[:,:, n_samples*val_split:]),
                                  torch.FloatTensor(lats[:,:, n_samples*val_split:]), 
                                  torch.FloatTensor(lons[:,:, n_samples*val_split:]), 
                                  torch.FloatTensor(times[:,:, n_samples*val_split:]),
                                  torch.FloatTensor(target_data[:,:, n_samples*val_split:]))

    val_dataset = TensorDataset(torch.FloatTensor(values_data[:,:, :n_samples*val_split]),
                                torch.FloatTensor(lats[:,:, :n_samples*val_split]),
                                torch.FloatTensor(lons[:,:, :n_samples*val_split]),
                                torch.FloatTensor(times[:,:, :n_samples*val_split]),
                                torch.FloatTensor(target_data[:,:, :n_samples*val_split]))

    train_dataload = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_dataload = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

    return train_dataload, val_dataload

def prepare_dataload_var1(data_dict, val_split=0.2, batch_size=32):# follow d老师
    if isinstance(data_dict, dict):
        values_data = data_dict['values']
        lats = data_dict['lats']
        lons = data_dict['lons']
        times = data_dict['times']
        target_data = data_dict['targets']
    else:
        values_data, lats, lons, times, target_data = data_dict

    n_samples = len(values_data)
    indcies = np.random.permutation(n_samples)
    val_size = int(n_samples * val_split)
    tarin_idx, val_idx = indcies[val_size:], indcies[:val_size]

    train_dataset = TensorDataset(torch.FloatTensor(values_data[tarin_idx]),
                                  torch.FloatTensor(lats[tarin_idx]), 
                                  torch.FloatTensor(lons[tarin_idx]), 
                                  torch.FloatTensor(times[tarin_idx]),
                                  torch.FloatTensor(target_data[tarin_idx]))

    val_dataset = TensorDataset(torch.FloatTensor(values_data[val_idx]),
                                torch.FloatTensor(lats[val_idx]),
                                torch.FloatTensor(lons[val_idx]),
                                torch.FloatTensor(times[val_idx]),
                                torch.FloatTensor(target_data[val_idx]))

    train_dataload = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_dataload = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

    return train_dataload, val_dataload


def main():
    model_ = transformer_3d(d_model=256, nhead=8, num_layers=6, pred_window=10, dropout=0.1)

    nsample, seq_len = 3000, 200
    values_data = np.random.randn(nsample, seq_len, 1)
    lats = np.random.uniform(20, 40, size=(nsample, seq_len, 1))
    lons = np.random.uniform(80, 120, size=(nsample, seq_len, 1))
    times = np.arange(seq_len).reshape(1, seq_len, 1)*np.ones((nsample, seq_len, 1))
    taregts = np.random.randn(nsample, 10, 1)

    data_dict = {
        'values': values_data,
        'lats': lats,
        'lons': lons,
        'times': times,
        'targets': taregts
    }
    train_dataload,  val_dataload = prepare_dataload_var1(data_dict)

    tarin_ = train(model=model_)

    train_losses, val_losses = tarin_.train(train_dataload, val_dataload)

    tarin_.plot_training()

    model_metrics, prediction, targets = tarin_.evaluate(val_dataload)

    return tarin_, model_metrics, prediction, targets

if __name__ == "__main__":
    tarin_, model_metrics, prediction, targets = main()