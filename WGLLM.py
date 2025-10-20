import pytorch_wavelets
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers.models.gpt2.modeling_gpt2 import GPT2Model
from gcn import GraphConvolution
from pykalman import KalmanFilter
from pytorch_wavelets import DWT2D, IDWT2D
import pywt
import numpy as np


class GCN(nn.Module):
    def __init__(self, nfeat, nhid, output, dropout):
        super(GCN, self).__init__()

        self.gc1 = GraphConvolution(nfeat, nhid)
        self.gc2 = GraphConvolution(nhid, output)
        self.dropout = dropout

    def forward(self, x, adj):
        x = F.relu(self.gc1(x, adj))
        x = F.dropout(x, self.dropout, training=self.training)
        # print(x.shape)
        x = self.gc2(x, adj)
        # print(x.shape)
        # print('a', F.log_softmax(x, dim=1).shape)
        return F.log_softmax(x, dim=1)


class GPT4TS(nn.Module):
    def __init__(self, device="cuda:0", gpt_layers=6):
        super(GPT4TS, self).__init__()
        self.gpt2 = GPT2Model.from_pretrained(
            "gpt2", output_attentions=True, output_hidden_states=True
        )  # loads a pretrained GPT-2 base model
        self.gpt2.h = self.gpt2.h[:gpt_layers]
        print("gpt2 = {}".format(self.gpt2))

        for i, (name, param) in enumerate(self.gpt2.named_parameters()):
            if "ln" in name or "wpe" in name:
                param.requires_grad = True
            else:
                param.requires_grad = False

    def forward(self, x):
        return self.gpt2(inputs_embeds=x).last_hidden_state


class ST_LLM(nn.Module):
    def __init__(
            self,
            device,
            adj,
            input_dim=3,
            channels=64,
            num_nodes=170,
            input_len=12,
            output_len=12,
            dropout=0.1,
    ):
        super().__init__()

        # attributes
        self.device = device
        self.num_nodes = num_nodes
        self.node_dim = channels
        self.input_len = input_len
        self.input_dim = input_dim
        self.output_len = output_len
        self.adj = adj
        self.adj = torch.Tensor(self.adj).to(self.device)

        if num_nodes == 170 or num_nodes == 307:
            time = 288
        elif num_nodes == 250 or num_nodes == 266:
            time = 48

        gpt_channel = 768

        self.start_conv = nn.Conv2d(
            self.input_dim * self.input_len, gpt_channel, kernel_size=(1, 1)
        )
        self.dwt = DWT(36)

        self.gcn = GCN(gpt_channel, self.node_dim, gpt_channel, dropout=dropout)

        self.gpt = GPT4TS(device=self.device, gpt_layers=6)

        self.regression_layer = nn.Conv2d(
            gpt_channel, self.output_len, kernel_size=(1, 1)
        )

    def param_num(self):
        return sum([param.nelement() for param in self.parameters()])

    def forward(self, history_data):
        batch_size, _, num_nodes, _ = history_data.shape

        history_data = history_data.transpose(1, 2).contiguous()
        history_data = (
            history_data.view(batch_size, num_nodes, -1).transpose(1, 2).unsqueeze(-1)
        )
        aa, ad, da, dd = self.dwt(history_data)

        aa = self.start_conv(aa)
        aa = self.gcn(aa, self.adj) + aa
        aa = aa.permute(0, 2, 1, 3).squeeze(-1)
        aa = self.gpt(aa)
        aa = aa.permute(0, 2, 1).unsqueeze(-1)
        prediction_aa = self.regression_layer(aa)
        prediction_aa = prediction_aa.detach().cpu().numpy()

        ad = self.start_conv(ad)
        ad = self.gcn(ad, self.adj) + ad
        ad = ad.permute(0, 2, 1, 3).squeeze(-1)
        ad = self.gpt(ad)
        ad = ad.permute(0, 2, 1).unsqueeze(-1)
        prediction_ad = self.regression_layer(ad).cpu().numpy()

        da = self.start_conv(da)
        da = self.gcn(da, self.adj) + da
        da = da.permute(0, 2, 1, 3).squeeze(-1)
        da = self.gpt(da)
        da = da.permute(0, 2, 1).unsqueeze(-1)
        prediction_da = self.regression_layer(da).cpu().numpy()

        dd = self.start_conv(dd)
        dd = self.gcn(dd, self.adj) + dd
        dd = dd.permute(0, 2, 1, 3).squeeze(-1)
        dd = self.gpt(dd)
        dd = dd.permute(0, 2, 1).unsqueeze(-1)
        prediction_dd = self.regression_layer(dd).cpu().numpy()

        pre_dict = {
            'aa': prediction_aa, 'ad': prediction_ad, 'da': prediction_da, 'dd': prediction_dd,
        }
        pre_list = [pre_dict]

        prediction = pywt.iswtn(pre_list, 'sym4', axes=(0, 1))

        # kalman_predictions = apply_kalman_filter(prediction)
        # kalman_predictions = torch.tensor(kalman_predictions, dtype=torch.float32).cuda(device=0)

        return prediction


def apply_kalman_filter(predictions):
    kf = KalmanFilter(initial_state_mean=0, n_dim_obs=4)
    kf = kf.em(predictions, n_iter=5)
    kalman_smoothed, _ = kf.smooth(predictions)
    return kalman_smoothed


class DWT(nn.Module):
    def __init__(self, channels):
        super(DWT, self).__init__()

        self.conv = nn.Conv2d(
            36, 36, kernel_size=(1, 1)
        )

        # self.conv1 = nn.Conv2d(channels, 768, kernel_size=3, stride=1, padding=1, dilation=1, groups=channels,
        #                        bias=False)
        # # conv_block_my(channels, channels, kernel_size = 3, stride=1, padding = 1, dilation=1)
        # self.conv5 = nn.Conv2d(channels, 768, kernel_size=3, stride=1, padding=5, dilation=5, groups=channels,
        #                        bias=False)
        # # conv_block_my(channels, channels, kernel_size = 3, stride=1, padding =5, dilation=5)
        # self.conv7 = nn.Conv2d(channels, 768, kernel_size=3, stride=1, padding=7, dilation=7, groups=channels,
        #                        bias=False)
        # # conv_block_my(channels, channels, kernel_size = 3, stride=1, padding =7, dilation=7)
        # self.conv9 = nn.Conv2d(channels, 768, kernel_size=3, stride=1, padding=9, dilation=9, bias=False)
        # # conv_block_my(channels, channels, kernel_size = 3, stride=1, padding =9, dilation=9)
        # self.conv_cat = nn.Conv2d(channels * 4, channels, kernel_size=3, stride=1, padding=1, dilation=1, bias=False)
        # # conv_block_my(channels*4, channels, kernel_size = 3, stride = 1,padding = 1, dilation=1)

    def forward(self, x):
        x_np = x.cpu().numpy()
        aaa = pywt.swtn(x_np, 'sym4', level=1, axes=(0, 1))
        # aaa[0]['aa'] = np.zeros_like(aaa[0]['aa'])
        # yh = pywt.iswtn(aaa, 'sym4', axes=(0, 1))
        # yh = torch.tensor(yh, dtype=torch.float32).cuda(device=0)
        # yl = torch.tensor(yl, dtype=torch.float32).cuda(device=0)

        yl = torch.from_numpy(aaa[0]['aa']).float().cuda(device=0)
        ylh = torch.from_numpy(aaa[0]['ad']).float().cuda(device=0)
        yhl = torch.from_numpy(aaa[0]['da']).float().cuda(device=0)
        yhh = torch.from_numpy(aaa[0]['dd']).float().cuda(device=0)

        # # 深度方向可分离卷积增强特征
        # rec_yl = self.conv(yl)
        # rec_lh = self.conv(ylh)
        # rec_hl = self.conv(yhl)
        # rec_hh = self.conv(yhh)

        return yl, ylh, yhl, yhh
