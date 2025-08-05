import torch
import torch.nn as nn
import torch.nn.functional as F

class ConvLSTMCell(nn.Module):
    def __init__(self, input_dim, hidden_dim, kernel_size):
        super().__init__()
        padding = kernel_size // 2
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim

        self.conv = nn.Conv2d(input_dim + hidden_dim, 4 * hidden_dim,
                              kernel_size=kernel_size, padding=padding)

    def forward(self, x, hidden):
        h_cur, c_cur = hidden
        combined = torch.cat([x, h_cur], dim=1)
        conv_output = self.conv(combined)
        cc_i, cc_f, cc_o, cc_g = torch.split(conv_output, self.hidden_dim, dim=1)
        i = torch.sigmoid(cc_i)
        f = torch.sigmoid(cc_f)
        o = torch.sigmoid(cc_o)
        g = torch.tanh(cc_g)

        c_next = f * c_cur + i * g
        h_next = o * torch.tanh(c_next)
        return h_next, c_next

class ConvLSTMEncoder(nn.Module):
    def __init__(self, input_dim, hidden_dims):
        super().__init__()
        self.hidden_dims = hidden_dims
        self.lstm_cells = nn.ModuleList([
            ConvLSTMCell(input_dim if i == 0 else hidden_dims[i - 1], hidden_dims[i], 3)
            for i in range(len(hidden_dims))
        ])

    def forward(self, x):  # x: (B, T, C, H, W)
        B, T, C, H, W = x.shape
        h = [torch.zeros(B, hd, H, W, device=x.device) for hd in self.hidden_dims]
        c = [torch.zeros(B, hd, H, W, device=x.device) for hd in self.hidden_dims]

        for t in range(T):
            inp = x[:, t]
            for i, cell in enumerate(self.lstm_cells):
                h[i], c[i] = cell(inp, (h[i], c[i]))
                inp = h[i]

        return h[-1]  
    
class ConvLSTMUNet(nn.Module):
    def __init__(self, input_channels=8, sequence_length=5):
        super().__init__()
        self.encoder = ConvLSTMEncoder(input_channels, [32, 64, 128])

        self.up1 = self._up_block(128, 64)
        self.up2 = self._up_block(64, 32)
        self.up3 = self._up_block(32, 16)
        self.out_conv = nn.Conv2d(16, 1, kernel_size=1)

    def _up_block(self, in_c, out_c):
        return nn.Sequential(
            nn.ConvTranspose2d(in_c, out_c, kernel_size=2, stride=2),
            nn.BatchNorm2d(out_c),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):  # x: (B, T, C, H, W)
        x = self.encoder(x)
        x = self.up1(x)
        x = self.up2(x)
        x = self.up3(x)
        x = self.out_conv(x)
        return x
