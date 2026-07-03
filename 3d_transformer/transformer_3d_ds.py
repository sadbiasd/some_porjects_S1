#deepseek-ver
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from torch.utils.data import Dataset, DataLoader
import math


class PositionalEncoding3D(nn.Module):
    """3D位置编码器"""
    def __init__(self, d_model, max_positions=(100, 100, 100)):
        super().__init__()
        self.d_model = d_model
        self.max_positions = max_positions
        
        # 为每个维度创建位置编码
        self.pe_x = self._create_positional_encoding(max_positions[0], d_model // 3)
        self.pe_y = self._create_positional_encoding(max_positions[1], d_model // 3)
        self.pe_z = self._create_positional_encoding(max_positions[2], d_model // 3)
        
    def _create_positional_encoding(self, max_len, d_model):
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * 
                           (-math.log(10000.0) / d_model))
        
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        return pe
    
    def forward(self, x):
        # x shape: (batch, seq_len, d_model)
        pe_x = self.pe_x[:x.shape[1], :self.d_model//3].to(x.device)
        pe_y = self.pe_y[:x.shape[1], :self.d_model//3].to(x.device)
        pe_z = self.pe_z[:x.shape[1], :self.d_model//3].to(x.device)
        
        pe = torch.cat([pe_x, pe_y, pe_z], dim=-1)
        return x + pe.unsqueeze(0)

class Transformer3DEncoder(nn.Module):
    """3D Transformer编码器"""
    def __init__(self, input_dim, d_model=256, nhead=8, num_layers=6, 
                 dim_feedforward=1024, dropout=0.1):
        super().__init__()
        
        self.input_projection = nn.Linear(input_dim, d_model)
        self.positional_encoding = PositionalEncoding3D(d_model)
        
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation='gelu',
            batch_first=True
        )
        
        self.transformer_encoder = nn.TransformerEncoder(
            encoder_layer, 
            num_layers=num_layers
        )
        
        self.dropout = nn.Dropout(dropout)
        self.layer_norm = nn.LayerNorm(d_model)
        
    def forward(self, x):
        # x shape: (batch, seq_len, input_dim)
        x = self.input_projection(x)
        x = self.positional_encoding(x)
        x = self.dropout(x)
        x = self.transformer_encoder(x)
        x = self.layer_norm(x)
        return x

class Transformer3DPredictor(nn.Module):
    """三维数据Transformer预测模型"""
    def __init__(self, input_dim, output_dim, d_model=256, nhead=8, 
                 num_encoder_layers=6, num_decoder_layers=3, 
                 dim_feedforward=1024, dropout=0.1):
        super().__init__()
        
        # 编码器
        self.encoder = Transformer3DEncoder(
            input_dim=input_dim,
            d_model=d_model,
            nhead=nhead,
            num_layers=num_encoder_layers,
            dim_feedforward=dim_feedforward,
            dropout=dropout
        )
        
        # 解码器层
        decoder_layer = nn.TransformerDecoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation='gelu',
            batch_first=True
        )
        
        self.decoder = nn.TransformerDecoder(
            decoder_layer,
            num_layers=num_decoder_layers
        )
        
        # 输出层
        self.output_projection = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model // 2, output_dim)
        )
        
        # 可学习的查询位置编码
        self.query_pos = nn.Parameter(torch.randn(1, 1, d_model))
        
    def forward(self, src, tgt=None, predict_len=1):
        """
        Args:
            src: 输入序列 (batch, src_len, input_dim)
            tgt: 目标序列（训练时使用）(batch, tgt_len, output_dim)
            predict_len: 预测长度（推理时使用）
        Returns:
            预测序列 (batch, predict_len, output_dim)
        """
        # 编码
        memory = self.encoder(src)  # (batch, src_len, d_model)
        
        if tgt is not None:
            # 训练模式：使用teacher forcing
            tgt_embed = self.input_projection_for_tgt(tgt)
            tgt_embed = tgt_embed + self.query_pos
            output = self.decoder(tgt_embed, memory)
            output = self.output_projection(output)
            return output
        else:
            # 推理模式：自回归生成
            predictions = []
            current_input = None
            
            for i in range(predict_len):
                if i == 0:
                    # 第一步：使用起始标记
                    tgt_embed = self.query_pos.expand(src.size(0), 1, -1)
                else:
                    # 后续步骤：使用上一步的预测
                    tgt_embed = self.output_projection_for_tgt(current_input)
                    tgt_embed = tgt_embed + self.query_pos
                
                output = self.decoder(tgt_embed, memory)
                pred = self.output_projection(output)
                predictions.append(pred)
                current_input = pred
            
            return torch.cat(predictions, dim=1)
    
    def input_projection_for_tgt(self, x):
        """将目标输入投影到d_model维度"""
        if hasattr(self, 'tgt_projection'):
            return self.tgt_projection(x)
        else:
            # 如果没有专门的投影层，使用输出投影的逆
            return F.linear(x, self.output_projection[0].weight.t())
    
    def output_projection_for_tgt(self, x):
        """将输出投影回输入空间用于自回归"""
        return x  # 简化版本，实际应用中可能需要更复杂的处理

class SimpleTransformer3D(nn.Module):
    """简化的3D Transformer，适合快速开始"""
    def __init__(self, input_dim, output_dim, d_model=128, nhead=4, 
                 num_layers=4, dropout=0.1):
        super().__init__()
        
        self.embedding = nn.Linear(input_dim, d_model)
        self.pos_encoder = PositionalEncoding3D(d_model)
        
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 4,
            dropout=dropout,
            batch_first=True
        )
        
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers)
        self.output_layer = nn.Linear(d_model, output_dim)
        
    def forward(self, x):
        """
        Args:
            x: (batch, seq_len, input_dim)
        Returns:
            (batch, output_len, output_dim)
        """
        x = self.embedding(x)
        x = self.pos_encoder(x)
        x = self.transformer(x)
        x = self.output_layer(x)
        return x

class TimeSeries3DDataset(Dataset):
    """三维时间序列数据集"""
    def __init__(self, data, input_len, output_len, transform=None):
        """
        Args:
            data: 三维数据 (samples, height, width, channels) 或 (samples, features)
            input_len: 输入序列长度
            output_len: 输出序列长度
            transform: 数据变换
        """
        self.data = torch.FloatTensor(data)
        self.input_len = input_len
        self.output_len = output_len
        self.transform = transform
        
        # 如果数据是3D的，需要flatten
        if len(data.shape) > 2:
            self.data = self.data.view(self.data.size(0), -1)
    
    def __len__(self):
        return len(self.data) - self.input_len - self.output_len + 1
    
    def __getitem__(self, idx):
        input_seq = self.data[idx:idx + self.input_len]
        target_seq = self.data[idx + self.input_len:idx + self.input_len + self.output_len]
        
        if self.transform:
            input_seq = self.transform(input_seq)
            target_seq = self.transform(target_seq)
        
        return input_seq, target_seq

def train_model(model, train_loader, val_loader, epochs=100, lr=0.001, 
                device='cuda', early_stopping_patience=10):
    """训练模型"""
    model = model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=5
    )
    criterion = nn.MSELoss()
    
    best_val_loss = float('inf')
    patience_counter = 0
    
    for epoch in range(epochs):
        # 训练阶段
        model.train()
        train_loss = 0
        for batch_idx, (src, tgt) in enumerate(train_loader):
            src, tgt = src.to(device), tgt.to(device)
            
            optimizer.zero_grad()
            output = model(src)
            
            # 确保输出维度匹配
            if output.shape[1] != tgt.shape[1]:
                output = output[:, :tgt.shape[1], :]
            
            loss = criterion(output, tgt)
            loss.backward()
            
            # 梯度裁剪
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            
            optimizer.step()
            train_loss += loss.item()
        
        avg_train_loss = train_loss / len(train_loader)
        
        # 验证阶段
        model.eval()
        val_loss = 0
        with torch.no_grad():
            for src, tgt in val_loader:
                src, tgt = src.to(device), tgt.to(device)
                output = model(src)
                if output.shape[1] != tgt.shape[1]:
                    output = output[:, :tgt.shape[1], :]
                val_loss += criterion(output, tgt).item()
        
        avg_val_loss = val_loss / len(val_loader)
        
        # 学习率调整
        scheduler.step(avg_val_loss)
        
        # 早停
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            patience_counter = 0
            # 保存最佳模型
            torch.save(model.state_dict(), 'best_model.pth')
        else:
            patience_counter += 1
            if patience_counter >= early_stopping_patience:
                print(f"Early stopping at epoch {epoch}")
                break
        
        if epoch % 10 == 0:
            print(f'Epoch {epoch}: Train Loss = {avg_train_loss:.6f}, '
                  f'Val Loss = {avg_val_loss:.6f}')
    
    return model

# 使用示例
def main():
    # 生成示例数据
    batch_size = 32
    seq_len = 50
    input_dim = 64  # 3D数据展平后的维度
    output_dim = 64
    input_len = 30
    output_len = 20
    
    # 创建示例数据
    train_data = np.random.randn(1000, input_dim)
    val_data = np.random.randn(200, input_dim)
    
    # 创建数据集
    train_dataset = TimeSeries3DDataset(train_data, input_len, output_len)
    val_dataset = TimeSeries3DDataset(val_data, input_len, output_len)
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    
    # 创建模型
    model = SimpleTransformer3D(
        input_dim=input_dim,
        output_dim=output_dim,
        d_model=128,
        nhead=4,
        num_layers=4,
        dropout=0.1
    )
    
    # 训练模型
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")
    
    trained_model = train_model(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        epochs=100,
        lr=0.001,
        device=device
    )
    
    # 推理示例
    trained_model.eval()
    with torch.no_grad():
        sample_input = torch.randn(1, input_len, input_dim).to(device)
        prediction = trained_model(sample_input)
        print(f"Input shape: {sample_input.shape}")
        print(f"Prediction shape: {prediction.shape}")

if __name__ == "__main__":    
    main()