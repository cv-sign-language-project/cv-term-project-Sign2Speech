# 파일명: model.py
import torch
import torch.nn as nn
import math


class PositionalEncoding(nn.Module):
    """표준 Sin/Cos Positional Encoding"""

    def __init__(self, d_model, dropout=0.1, max_len=5000):
        super(PositionalEncoding, self).__init__()
        self.dropout = nn.Dropout(p=dropout)

        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)  # [1, max_len, d_model]
        self.register_buffer('pe', pe)

    def forward(self, x):
        # x shape: [Batch, Seq_len, d_model]
        x = x + self.pe[:, :x.size(1), :]
        return self.dropout(x)


class SignTransformer(nn.Module):
    """키포인트 시퀀스 분류를 위한 트랜스포머 모델"""

    def __init__(self, input_dim=81, model_dim=128, nhead=4, num_layers=3, num_classes=100, dropout=0.2):
        super(SignTransformer, self).__init__()

        self.model_dim = model_dim

        # 1. 입력 임베딩 (81 -> 128)
        self.input_embedding = nn.Linear(input_dim, model_dim)

        # 2. 위치 인코딩
        self.pos_encoder = PositionalEncoding(model_dim, dropout)

        # 3. 트랜스포머 인코더
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=model_dim,
            nhead=nhead,
            dropout=dropout,
            batch_first=True  # (Batch, Seq, Feature)
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

        # 4. 분류기
        # (시퀀스 출력의 평균을 사용)
        self.classifier = nn.Linear(model_dim, num_classes)

        self.init_weights()

    def init_weights(self):
        initrange = 0.1
        self.input_embedding.weight.data.uniform_(-initrange, initrange)
        self.classifier.bias.data.zero_()
        self.classifier.weight.data.uniform_(-initrange, initrange)

    def forward(self, src):
        # src shape: (Batch_size, Seq_len, Input_dim=81)

        # 1. Embedding
        src = self.input_embedding(src) * math.sqrt(self.model_dim)
        # 2. Positional Encoding
        src = self.pos_encoder(src)

        # 3. Transformer Encoder
        output = self.transformer_encoder(src)  # (B, T, D)

        # 4. Global Average Pooling (시퀀스 차원을 평균)
        output = output.mean(dim=1)  # (B, D)

        # 5. Classifier
        output = self.classifier(output)  # (B, Num_classes)

        return output