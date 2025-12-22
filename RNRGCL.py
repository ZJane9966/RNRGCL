import time
import torch.nn.functional as F
import torch
import torch.nn as nn
import copy
from torch_geometric.nn import GCNConv
from collections import OrderedDict

class MyDecoder(torch.nn.Module):
    def __init__(self, in_channels, hidden_channels, out_channels):
        super(MyDecoder, self).__init__()
        self.conv2 = GCNConv(hidden_channels, out_channels)

    def forward(self, x, edge_index):
        x = self.conv2(x, edge_index)
        return x


class SAGCL(torch.nn.Module):
    def __init__(self, in_channels, hidden_channels, out_channels):
        super(SAGCL, self).__init__()
        self.conv1 = GCNConv(in_channels, hidden_channels)
        self.conv2 = GCNConv(hidden_channels, out_channels)

    def forward(self, x, edge_index):
        x = self.conv1(x, edge_index)
        x = F.relu(x)
        x = F.dropout(x, p=0.5, training=self.training)
        x = self.conv2(x, edge_index)
        return x


class ProjectionHead(torch.nn.Module):
    def __init__(self, in_channels, out_channels):
        super(ProjectionHead, self).__init__()
        self.fc1 = torch.nn.Linear(in_channels, out_channels)
        self.norm_input = Norm(in_channels)
        self.norm_layer = Norm( out_channels)
        self.dropout = 0.5

    def forward(self, x):
        x_input = self.norm_input(x)
        x = self.fc1(x_input)
        x = F.dropout(x, self.dropout, training=self.training)
        x_dis = get_feature_dis(self.norm_layer(x))
        return self.norm_layer(x), x_dis

class ToDecoder(torch.nn.Module):
    def __init__(self, in_channels, out_channels):
        super(ToDecoder, self).__init__()
        self.fc2 = torch.nn.Linear(in_channels, out_channels)
    def forward(self, x):
        return self.fc2(x)

class ClassificationHead(torch.nn.Module):
    def __init__(self, in_channels, out_channels):
        super(ClassificationHead, self).__init__()
        # self.fc1 = torch.nn.Linear(in_channels, in_channels)
        self.fc2 = torch.nn.Linear(in_channels, out_channels)

    def forward(self, x):
        return F.log_softmax(self.fc2(x), dim=1)


class Norm(nn.Module):
    def __init__(self, d_model, eps=1e-6):
        super().__init__()
        self.size = d_model
        self.alpha = nn.Parameter(torch.ones(self.size))
        self.bias = nn.Parameter(torch.zeros(self.size))
        self.eps = eps

    def forward(self, x):
        norm = self.alpha * (x - x.mean(dim=-1, keepdim=True)) \
               / (x.std(dim=-1, keepdim=True) + self.eps) + self.bias
        return norm

class FeedForward(nn.Module):
    def __init__(self, d_model, d_ff=2048, dropout=0.1):
        super().__init__()

        # We set d_ff as a default to 2048
        self.linear_1 = nn.Linear(d_model, d_ff)
        self.dropout = nn.Dropout(dropout)
        self.linear_2 = nn.Linear(d_ff, d_model)

    def forward(self, x):
        x = self.dropout(F.relu(self.linear_1(x)))
        x = self.linear_2(x)
        return x

def get_clones(module, N):
    return nn.ModuleList([copy.deepcopy(module) for i in range(N)])


def get_feature_dis(x):
    x_dis = x@x.T
    mask = torch.eye(x_dis.shape[0]).to(x.device)
    x_sum = torch.sum(x**2, 1).reshape(-1, 1)
    x_sum = torch.sqrt(x_sum).reshape(-1, 1)
    x_sum = x_sum @ x_sum.T
    x_dis = (1-mask) * x_dis*(x_sum**(-1))
    return x_dis

def get_feature_dis2(x1, x2):
    x_dis = x1@x2.T
    mask = torch.eye(x_dis.shape[0]).to(x1.device)
    x_sum = torch.sum(x1@x2.T, 1).reshape(-1, 1)
    x_sum = torch.sqrt(x_sum).reshape(-1, 1)
    x_sum = x_sum @ x_sum.T
    x_dis = (1-mask) * x_dis*(x_sum**(-1))
    return x_dis

def get_A_r(adj, r):
    adj_label = adj
    for i in range(r - 1):
        adj_label = adj_label @ adj
    return adj_label


def Ncontrast(x_dis1, x_dis2, adj_label, xp1, xp2, tau = 1, train_index_sort=None, train_index_sort2=None):
    x_dis1 = torch.exp(tau * x_dis1)
    x_dis_sum_mid = torch.sum(x_dis1, 1)
    x_dis_sum_pos_mid = torch.sum(x_dis1 * adj_label, 1)
    x_dis_sum1 = x_dis_sum_mid[train_index_sort]
    x_dis_sum_pos = x_dis_sum_pos_mid[train_index_sort]
    x_dis2 = torch.exp(tau * x_dis2)
    x_dis_sum_mid2 = torch.sum(x_dis2, 1)
    x_dis_sum_pos_mid2 = torch.sum(x_dis2 * adj_label, 1)
    x_dis_sum2 = x_dis_sum_mid2[train_index_sort2]
    x_dis_sum = x_dis_sum1 + x_dis_sum2
    x_dis_sum_pos2 = x_dis_sum_pos_mid2[train_index_sort2]
    x_dis_avg = (x_dis1 + x_dis2) / 2
    adj_label = torch.mul(adj_label, x_dis_avg)
    x_dis3 = get_feature_dis2(xp1, xp2)
    x_dis3 = torch.exp(tau * x_dis3)
    x_dis_sum_pos3 = torch.sum(x_dis3 * adj_label)
    x_dis_sum_pos3 = torch.sum(F.mse_loss(xp1, xp2))

    loss = -torch.log((x_dis_sum_pos + x_dis_sum_pos2 + x_dis_sum_pos3) * (x_dis_sum**(-1))+1e-8).mean()
    return loss

def myloss(x_dis, tau = 1, train_index_sort=None):
    x_dis = torch.exp(tau * x_dis)
    x_dis_sum_mid = torch.sum(x_dis, 1)
    x_dis_sum = x_dis_sum_mid[train_index_sort]
    loss = -torch.log(1 * (x_dis_sum ** (-1)) + 1e-8).mean()
    return loss

def row_normalize(A):
    """Row-normalize dense matrix"""
    eps = 2.2204e-16
    rowsum = A.sum(dim=-1).clamp(min=0.) + eps
    r_inv = rowsum.pow(-1)
    A = r_inv.unsqueeze(-1) * A
    return A

def custom_dropout_features(x, p=0.5, training=True):
    if training:
        mask = torch.bernoulli(torch.full_like(x, 1 - p))
        return x * mask
    else:
        return x

def dynamic_cross_entropy_loss(p1, p2, p, labels):
    pseudo_labels1 = p1.argmax(dim=1)
    pseudo_labels2 = p2.argmax(dim=1)
    pseudo_labels = p.argmax(dim=1)
    consistent_mask = (pseudo_labels1 == pseudo_labels2)
    consistent_num = (consistent_mask==True).sum()
    loss = F.cross_entropy(p[consistent_mask], labels[consistent_mask])
    return loss, consistent_num


def manifoldloss(xpc, xm):
    loss = torch.mean(torch.sum(xpc - xm))
    return loss


class Norm(nn.Module):
    def __init__(self, d_model, eps=1e-6):
        super().__init__()
        self.size = d_model
        self.alpha = nn.Parameter(torch.ones(self.size))
        self.bias = nn.Parameter(torch.zeros(self.size))
        self.eps = eps
    def forward(self, x):
        norm = self.alpha * (x - x.mean(dim=-1, keepdim=True)) \
               / (x.std(dim=-1, keepdim=True) + self.eps) + self.bias
        return norm

def clean_noisy_labels(out, p, p1, p2, pp, p_add, adj, y, train_mask,num_nodes, threshold=0.8):
    max_va_pos = p.max(1)[0] + p_add
    max_va_pos_index = max_va_pos >= pp
    max_va_pos1 = p1.max(1)[0] + p_add
    max_va_pos_index1 = max_va_pos1 >= pp
    max_va_pos2 = p2.max(1)[0] + p_add
    max_va_pos_index2 = max_va_pos2 >= pp
    pre_value_max, pre_index_max = p.max(1)
    pre_value_max1, pre_index_max1 = p1.max(1)
    pre_value_max2, pre_index_max2 = p2.max(1)
    noisy_labels = y.clone()
    for i in range(num_nodes):
        if i in train_mask:
            continue
        if pre_index_max2[i] == pre_index_max[i] and pre_index_max1[i] == pre_index_max[i]:
            noisy_labels[i] = pre_index_max2[i]
    return noisy_labels


