import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import math

class SpatialTemporalTransformer(nn.Module):
    def __init__(self, input_channels=1, seq_len=10, height=32, width=32, d_model=512, nhead=8, num_layers=6, output_channels=1, pred_len=5):
        super(SpatialTemporalTransformer, self).__init__()
        self.seq_len = seq_len
        self.height = height
        self.width = width
        self.d_model = d_model
        self.pred_len = pred_len

        # Spatial feature extraction using 3D CNN
        self.spatial_encoder = nn.Sequential(
            nn.Conv3d(input_channels, 64, kernel_size=(3, 3, 3), padding=(1, 1, 1)),
            nn.ReLU(),
            nn.Conv3d(64, 128, kernel_size=(3, 3, 3), padding=(1, 1, 1)),
            nn.ReLU(),
            nn.AdaptiveAvgPool3d((seq_len, height // 4, width // 4))  # Reduce spatial dims
        )

        # Flatten spatial dims and project to d_model
        self.flatten = nn.Flatten(start_dim=2)  # Keep batch and seq dims
        self.spatial_proj = nn.Linear(128 * (height // 4) * (width // 4), d_model)

        # Positional encoding for temporal sequence
        self.pos_encoder = PositionalEncoding(d_model, max_len=seq_len + pred_len)

        # Transformer encoder
        encoder_layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead, dim_feedforward=2048, dropout=0.1)
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

        # Decoder for prediction
        self.decoder = nn.Linear(d_model, output_channels * height * width)

    def forward(self, x):
        # x: (batch, seq_len, channels, height, width)
        batch_size = x.size(0)

        # Rearrange to (batch, channels, seq_len, height, width) for 3D conv
        x = x.permute(0, 2, 1, 3, 4)

        # Spatial encoding
        spatial_features = self.spatial_encoder(x)  # (batch, 128, seq_len, h//4, w//4)

        # Flatten spatial dims
        spatial_features = self.flatten(spatial_features)  # (batch, seq_len, 128 * h//4 * w//4)

        # Project to d_model
        temporal_input = self.spatial_proj(spatial_features)  # (batch, seq_len, d_model)

        # Add positional encoding
        temporal_input = self.pos_encoder(temporal_input.permute(1, 0, 2))  # (seq_len, batch, d_model)

        # Transformer encoding
        encoded = self.transformer_encoder(temporal_input)  # (seq_len, batch, d_model)

        # For prediction, we can use the last encoded state or average
        # Here, we'll use the last time step for prediction
        last_encoded = encoded[-1]  # (batch, d_model)

        # Decode to spatial output
        output = self.decoder(last_encoded)  # (batch, output_channels * height * width)

        # Reshape to (batch, output_channels, height, width)
        output = output.view(batch_size, output_channels, self.height, self.width)

        return output

class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=5000):
        super(PositionalEncoding, self).__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0).transpose(0, 1)
        self.register_buffer('pe', pe)

    def forward(self, x):
        return x + self.pe[:x.size(0), :]

# Example usage
if __name__ == "__main__":
    # Parameters
    batch_size = 4
    seq_len = 10
    height = 32
    width = 32
    channels = 1

    # Create model
    model = SpatialTemporalTransformer(input_channels=channels, seq_len=seq_len, height=height, width=width)

    # Dummy input: (batch, seq_len, channels, height, width)
    x = torch.randn(batch_size, seq_len, channels, height, width)

    # Forward pass
    output = model(x)
    print(f"Input shape: {x.shape}")
    print(f"Output shape: {output.shape}")  # Should be (batch, 1, height, width)

    # For multi-step prediction, you can modify the model to output a sequence
    # This is a single-step prediction example</content>
#<parameter name="filePath">d:\yilw\pythonProject4\transformer_3d.py