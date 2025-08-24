# -*- coding: utf-8 -*-
import torch
import torch.nn as nn


class PositionEncoding(nn.Module):
    def __init__(self, d_model, max_len):
        super(PositionEncoding, self).__init__()
        self.pos_table = torch.zeros(max_len, d_model)
        # 必须unsqueeze扩充维度，否则无法使用广播机制。
        # 广播机制是从右向左比较大小；维数不同，遇1调整，维数小的向左扩充一个维度且维度值为1。之后各自的维度值为1的都调整为与对应的大的维度值相同。
        pos = torch.arange(0, max_len).float().unsqueeze(dim=1)  
        _2i = torch.arange(0, d_model, step=2).float()
        self.pos_table[:, 0::2] = torch.sin(pos / (10000**(_2i/d_model)))
        self.pos_table[:, 1::2] = torch.cos(pos / (10000**(_2i/d_model)))


    def forward(self, enc_inputs):
        enc_inputs += self.pos_table[:enc_inputs.size(1), :]

        return enc_inputs


if __name__ == "__main__":
    enc_inputs = torch.tensor([[1, 2, 3, 4, 0], [1, 5, 6, 3, 7], [1, 2, 8, 4, 0]])
    d_model = 512
    src_vocab_size = 9
    token_embedding = nn.Embedding(src_vocab_size, d_model)
    embedded_tokens = token_embedding(enc_inputs)

    Position_Encoder = PositionEncoding(d_model, 5)
    pos_enc_inputs = Position_Encoder(embedded_tokens)
    print(pos_enc_inputs[1])