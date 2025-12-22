from predictor.Base_Predictor import Predictor
from predictor.module.RNRGCL import RNRGCL, dynamic_cross_entropy_loss
from predictor.module.RNRGCL import ProjectionHead, ClassificationHead, MyDecoder, ToDecoder
from predictor.module.RNRGCL import get_A_r, Ncontrast
import torch
import numpy as np
np.set_printoptions(suppress=True)
import time
from copy import deepcopy
import nni
from torch_geometric.utils import dropout_adj, mask_feature
import torch.nn.functional as F
from sklearn.manifold import TSNE
import matplotlib.pyplot as plt


class rnrgcl_Predictor(Predictor):
    def __init__(self, conf, data, device='cuda:0'):
        super().__init__(conf, data, device)

    def method_init(self, conf, data):
        self.model = RNRGCL(in_channels=conf.model['n_feat'], hidden_channels=conf.model['n_hidden'],
                           out_channels=conf.model['n_hidden'],).to(self.device)
        self.todecoder = ToDecoder(in_channels=conf.model['n_hidden'], out_channels=conf.model['n_hidden']).to(self.device)
        self.decoder = MyDecoder(in_channels=conf.model['n_feat'], hidden_channels=conf.model['n_hidden'],
                           out_channels=conf.model['n_hidden'],).to(self.device)
        self.proj_head = ProjectionHead(in_channels=conf.model['n_hidden'], out_channels=conf.model['n_hidden']).to(self.device)
        self.class_head = ClassificationHead(in_channels=conf.model['n_hidden'], out_channels=conf.model['n_classes']).to(self.device)
        self.optim = torch.optim.Adam(
            list(self.model.parameters()) + list(self.proj_head.parameters()) + list(self.decoder.parameters()) +
            list(self.class_head.parameters()) + list(self.todecoder.parameters()), lr=self.conf.training['lr'],
            weight_decay=self.conf.training['weight_decay'])
        self.tau = conf.model['tau']
        self.order = conf.model['order']
        self.r1 = conf.model['r1']
        self.r2 = conf.model['r2']
        self.IsGraNoise = conf.model['IsGraNoise']
        self.SamSe = conf.model['SamSe']
        self.P_sel_onehot = conf.model['P_sel_onehot']
        self.P_sel = conf.model['P_sel']
        self.P_gra_sel = conf.model['P_gra_sel']
        self.P_add = conf.model['P_add']
        self.P_a = conf.model['P_a']

    def get_prediction(self, features, adj, label=None, mask=None):
        adj_ = self.edge_index
        output = self.model(features, adj_)
        loss, acc = None, None
        if (label is not None) and (mask is not None):
            edge_index1, _ = dropout_adj(adj_, p=0.3)
            edge_index2, _ = dropout_adj(adj_, p=0.3)
            x1 = mask_feature(features, p=0.3)[0]
            x2 = mask_feature(features, p=0.3)[0]
            h1 = self.model(x1, edge_index1)
            h2 = self.model(x2, edge_index2)
            x_dis1 = self.proj_head(h1)
            x_dis2 = self.proj_head(h2)
            p1 = self.class_head(h1)
            p2 = self.class_head(h2)
            loss_sup = dynamic_cross_entropy_loss(p1[mask], p2[mask], label[mask])
            loss = loss_sup
            acc = self.metric(label[mask].cpu().numpy(), self.class_head(output)[mask].detach().cpu().numpy())
        return output, loss, acc

    def train(self):
        features, adj = self.feats, self.adj
        train_all_pos_bool = torch.ones(self.noisy_label.size(0))
        train_unsel = torch.cat((torch.tensor(self.val_mask), torch.tensor(self.test_mask)), dim=0).to(self.noisy_label.device)
        train_all_pos_bool[train_unsel] = 0
        train_all_pos = train_all_pos_bool.to(self.device)
        adj_label = get_A_r(adj, self.order)
        ones = torch.sparse.torch.eye(self.n_classes).to(self.device)
        self.labels_oneHot = ones.index_select(0, self.noisy_label)
        PP = 0
        numpy_array = np.empty(200, dtype=np.float32)
        for epoch in range(self.conf.training['n_epochs']):
            improve = ''
            t0 = time.time()
            self.model.train()
            self.decoder.train()
            self.optim.zero_grad()
            adj_ = self.edge_index
            output = self.model(features, adj_)
            edge_index1, _ = dropout_adj(adj_, p=0.3)
            edge_index2, _ = dropout_adj(adj_, p=0.3)
            x1 = mask_feature(features, p=0.3)[0]
            x2 = mask_feature(features, p=0.3)[0]
            h1 = self.model(x1, edge_index1)
            h2 = self.model(x2, edge_index2)
            xp1, x_dis1 = self.proj_head(h1)
            xp2, x_dis2 = self.proj_head(h2)
            h11 = mask_feature(h1)
            h22 = mask_feature(h1)
            h11 = self.todecoder(h1)
            h22 = self.todecoder(h2)
            h11 = self.decoder(h11, adj_)
            h22 = self.decoder(h22, adj_)
            loss_rec = F.mse_loss(h1, h11) + F.mse_loss(h2, h22) + F.mse_loss(h11, h22)
            p1 = self.class_head(h1)
            p2 = self.class_head(h2)
            p = self.class_head(output)
            loss_sup, consistent_num = dynamic_cross_entropy_loss(p1[self.train_mask], p2[self.train_mask], p[self.train_mask], self.labels_oneHot[self.train_mask])
            numpy_array[epoch] = consistent_num.cpu().numpy()
            max_va_pos1 = p1.max(1)[0] + self.P_add
            max_va_pos2 = p2.max(1)[0] + self.P_add
            max_va_pos_index1 = max_va_pos1 >= PP
            max_va_pos_index2 = max_va_pos2 >= PP
            loss_ncon1 = Ncontrast(x_dis1, x_dis2, adj_label, xp1, xp2, tau=1, train_index_sort=max_va_pos_index1, train_index_sort2=max_va_pos_index2
            loss_train = loss_sup + self.r1 * loss_ncon1 + self.r2 * loss_rec
            loss_train.backward()
            self.optim.step()
            acc_train = self.metric(self.noisy_label[self.train_mask].cpu().numpy(),
                                    self.class_head(output)[self.train_mask].detach().cpu().numpy())
            loss_val, acc_val = self.evaluate(self.noisy_label, self.val_mask)
            flag, flag_earlystop = self.recoder.add(loss_val, acc_val)
            if flag:
                improve = '*'
                better_inex = 1
                self.total_time = time.time() - self.start_time
                if epoch > self.conf.training['warmup_num'] and better_inex:
                    x_dis_mid = ((x_dis1+x_dis2)/2).detach().clone()
                    x_dis_mid = x_dis_mid * adj_label
                    val_, pos_ = torch.topk(x_dis_mid, int(x_dis_mid.size(0) * (1 - self.P_gra_sel)))
                    adj_label = torch.where(x_dis_mid > val_[:, -1].unsqueeze(1), x_dis_mid * 10, 0)
                    if self.SamSe:
                        PP = self.P_sel_onehot
                    if self.conf.training['debug']:
                        print("\n --> A new loop after graph update")
            elif flag_earlystop:
                break
            if self.conf.training['debug']:
                nni.report_intermediate_result(acc_val)
                print(
                    "Epoch {:05d} | Time(s) {:.4f} | Loss(train) {:.4f} | Acc(train) {:.4f} | Loss(val) {:.4f} | Acc(val) {:.4f} | {}".format(
                        epoch + 1, time.time() - t0, loss_train.item(), acc_train, loss_val, acc_val, improve))
        loss_test, acc_test = self.test(self.test_mask)
        self.result['test'] = acc_test
        if self.conf.training['debug']:
            print('Optimization Finished!')
            print('Time(s): {:.4f}'.format(self.total_time))
            print("Loss(test) {:.4f} | Acc(test) {:.4f}".format(loss_test.item(), acc_test))
        return self.result

    def evaluate(self, label, mask):
        self.model.eval()
        self.class_head.eval()
        features, adj = self.feats, self.edge_index
        with torch.no_grad():
            feats = self.model(features, adj)
            output = self.class_head(feats)
        loss = self.loss_fn(output[mask], label[mask])
        acc = self.metric(label[mask].cpu().numpy(), output[mask].detach().cpu().numpy())
        return loss, acc