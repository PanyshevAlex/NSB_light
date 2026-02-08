import torch

from torch_geometric.loader import TemporalDataLoader
from torch_geometric.nn import TGNMemory
from torch_geometric.nn.models.tgn import (
    IdentityMessage,
    # LastAggregator,
    MeanAggregator,
    LastNeighborLoader,
)

import pytorch_lightning
from torchmetrics import MeanMetric, MaxMetric



from modules.decoder import NodePredictor
from modules.emb_module import GraphAttentionEmbedding
from tgb.nodeproppred.dataset_pyg import PyGNodePropPredDataset
from tgb.nodeproppred.evaluate import Evaluator
from tgb.utils.utils import set_random_seed



from models.mtgn import MTGNMemory, LastAggregator
from models.embmodule import MGraphAttentionEmbedding
from models.msgmodule import EncodeIndexModule

from tgb.nodeproppred.dataset import NodePropPredDataset
from tgb.nodeproppred.dataset_pyg import PyGNodePropPredDataset
from typing import Tuple, Optional, Callable
from torch_geometric.data import InMemoryDataset
import numpy as np
import click

from torch import Tensor
from torch.nn import Linear


import copy
from typing import Callable, Dict, Tuple

import torch
from torch import Tensor
from torch.nn import GRUCell, RNNCell, Linear

from torch_geometric.nn.inits import zeros
from torch_geometric.utils import scatter

from torch_geometric.utils._scatter import scatter_argmax

TGNMessageStoreType = Dict[int, Tuple[Tensor, Tensor, Tensor, Tensor]]

class TimeEncoder(torch.nn.Module):
    def __init__(self, out_channels: int):
        super().__init__()
        self.out_channels = out_channels
        self.lin = Linear(1, out_channels)

    def reset_parameters(self):
        self.lin.reset_parameters()

    def forward(self, t: Tensor) -> Tensor:
        return self.lin(t.view(-1, 1)).cos()

class DyrepLastAggregator(torch.nn.Module):
    def forward(self, msg: Tensor, index: Tensor, t: Tensor, dim_size: int):
        argmax = scatter_argmax(t, index, dim=0, dim_size=dim_size)
        out = msg.new_zeros((dim_size, msg.size(-1)))
        mask = argmax < msg.size(0)  # Filter items with at least one entry.
        out[mask] = msg[argmax[mask]]
        return out


class DyRepMemory(torch.nn.Module):
    r"""
    Based on intuitions from TGN Memory...
    Differences with the original TGN Memory:
        - can use source or destination embeddings in message generation
        - can use a RNN or GRU module as the memory updater

    Args:
        num_nodes (int): The number of nodes to save memories for.
        raw_msg_dim (int): The raw message dimensionality.
        memory_dim (int): The hidden memory dimensionality.
        time_dim (int): The time encoding dimensionality.
        message_module (torch.nn.Module): The message function which
            combines source and destination node memory embeddings, the raw
            message and the time encoding.
        aggregator_module (torch.nn.Module): The message aggregator function
            which aggregates messages to the same destination into a single
            representation.
        memory_updater_type (str): specifies whether the memory updater is GRU or RNN
        use_src_emb_in_msg (bool): whether to use the source embeddings 
            in generation of messages
        use_dst_emb_in_msg (bool): whether to use the destination embeddings 
            in generation of messages
    """
    def __init__(self, num_nodes: int, raw_msg_dim: int, memory_dim: int,
                 time_dim: int, idx_dim: int, message_module: Callable,
                 aggregator_module: Callable, memory_updater_type: str,
                 use_src_emb_in_msg: bool = False, use_dst_emb_in_msg: bool = False, aggr_dropout=0., past_mem_dropout=0.):
        super().__init__()

        self.num_nodes = num_nodes
        self.raw_msg_dim = raw_msg_dim
        self.memory_dim = memory_dim
        self.time_dim = time_dim

        self.msg_s_module = message_module
        self.msg_d_module = copy.deepcopy(message_module)
        self.aggr_module = aggregator_module
        self.time_enc = TimeEncoder(time_dim)
        
        self.use_idx_enc = (idx_dim != -1)
        if self.use_idx_enc:
            self.idx_enc = TimeEncoder(idx_dim)

        assert memory_updater_type in ['gru', 'rnn'], "Memor updater can be either `rnn` or `gru`."
        if memory_updater_type == 'gru':  # for TGN
            self.memory_updater = GRUCell(message_module.out_channels, memory_dim)
        elif memory_updater_type == 'rnn':  # for JODIE & DyRep
            self.memory_updater = RNNCell(message_module.out_channels, memory_dim)
        else:
            raise ValueError("Undefined memory updater!!! Memory updater can be either 'gru' or 'rnn'.")
        
        self.use_src_emb_in_msg = use_src_emb_in_msg
        self.use_dst_emb_in_msg = use_dst_emb_in_msg

        self.register_buffer('memory', torch.empty(num_nodes, memory_dim))
        last_update = torch.empty(self.num_nodes, dtype=torch.long)
        self.register_buffer('last_update', last_update)
        self.register_buffer('_assoc', torch.empty(num_nodes,
                                                   dtype=torch.long))

        self.msg_s_store = {}
        self.msg_d_store = {}

        self.reset_parameters()
        
        self.aggr_dropout = torch.nn.Dropout(p=aggr_dropout)
        self.past_mem_dropout = torch.nn.Dropout(p=past_mem_dropout)

    @property
    def device(self) -> torch.device:
        return self.time_enc.lin.weight.device

    def reset_parameters(self):
        r"""Resets all learnable parameters of the module."""
        if hasattr(self.msg_s_module, 'reset_parameters'):
            self.msg_s_module.reset_parameters()
        if hasattr(self.msg_d_module, 'reset_parameters'):
            self.msg_d_module.reset_parameters()
        if hasattr(self.aggr_module, 'reset_parameters'):
            self.aggr_module.reset_parameters()
            
        if self.use_idx_enc:
            self.idx_enc.reset_parameters()
            
        self.time_enc.reset_parameters()
        self.memory_updater.reset_parameters()
        self.reset_state()

    def reset_state(self):
        """Resets the memory to its initial state."""
        zeros(self.memory)
        zeros(self.last_update)
        self._reset_message_store()

    def detach(self):
        """Detaches the memory from gradient computation."""
        self.memory.detach_()

    def forward(self, n_id: Tensor) -> Tuple[Tensor, Tensor]:
        """Returns, for all nodes :obj:`n_id`, their current memory and their
        last updated timestamp."""
        if self.training:
            memory, last_update = self._get_updated_memory(n_id)
        else:
            memory, last_update = self.memory[n_id], self.last_update[n_id]

        return memory, last_update

    def update_state(self, src: Tensor, dst: Tensor, t: Tensor, raw_msg: Tensor, 
                     embeddings: Tensor = None, assoc: Tensor = None):
        """Updates the memory with newly encountered interactions
        :obj:`(src, dst, t, raw_msg)`."""
        n_id = torch.cat([src, dst]).unique()
        
        if self.training:
            self._update_memory(n_id, embeddings, assoc)
            self._update_msg_store(src, dst, t, raw_msg, self.msg_s_store)
            self._update_msg_store(dst, src, t, raw_msg, self.msg_d_store)
        else:
            self._update_msg_store(src, dst, t, raw_msg, self.msg_s_store)
            self._update_msg_store(dst, src, t, raw_msg, self.msg_d_store)
            self._update_memory(n_id, embeddings, assoc)

    def _reset_message_store(self):
        i = self.memory.new_empty((0, ), device=self.device, dtype=torch.long)
        msg = self.memory.new_empty((0, self.raw_msg_dim), device=self.device)
        # Message store format: (src, dst, t, msg)
        self.msg_s_store = {j: (i, i, i, msg) for j in range(self.num_nodes)}
        self.msg_d_store = {j: (i, i, i, msg) for j in range(self.num_nodes)}

    def _update_memory(self, n_id: Tensor, embeddings: Tensor = None, assoc: Tensor = None):
        memory, last_update = self._get_updated_memory(n_id, embeddings, assoc)
        self.memory[n_id] = memory
        self.last_update[n_id] = last_update

    def _get_updated_memory(self, n_id: Tensor, embeddings: Tensor = None, assoc: Tensor = None) -> Tuple[Tensor, Tensor]:
        self._assoc[n_id] = torch.arange(n_id.size(0), device=n_id.device)

        # Compute messages (src -> dst).
        msg_s, t_s, src_s, dst_s = self._compute_msg(n_id, self.msg_s_store,
                                                     self.msg_s_module, embeddings, assoc)                                          

        # Compute messages (dst -> src).
        msg_d, t_d, src_d, dst_d = self._compute_msg(n_id, self.msg_d_store,
                                                     self.msg_d_module, embeddings, assoc)

        # Aggregate messages.
        idx = torch.cat([src_s, src_d], dim=0)
        msg = torch.cat([msg_s, msg_d], dim=0)
        t = torch.cat([t_s, t_d], dim=0)
        aggr = self.aggr_module(msg, self._assoc[idx], t, n_id.size(0))

        # Get local copy of updated memory.
        memory = self.memory_updater(
            self.aggr_dropout(aggr), 
            self.past_mem_dropout(self.memory[n_id]),
        )

        # Get local copy of updated `last_update`.
        dim_size = self.last_update.size(0)
        last_update = scatter(t, idx, 0, dim_size, reduce='max')[n_id]

        return memory, last_update

    def _update_msg_store(self, src: Tensor, dst: Tensor, t: Tensor,
                          raw_msg: Tensor, msg_store):
        n_id, perm = src.sort()
        n_id, count = n_id.unique_consecutive(return_counts=True)
        for i, idx in zip(n_id.tolist(), perm.split(count.tolist())):
            msg_store[i] = (src[idx], dst[idx], t[idx], raw_msg[idx])

    def _compute_msg(self, n_id: Tensor, msg_store: TGNMessageStoreType, msg_module: Callable, 
                     embeddings: Tensor = None, assoc: Tensor = None):
        data = [msg_store[i] for i in n_id.tolist()]
        src, dst, t, raw_msg = list(zip(*data))
        src = torch.cat(src, dim=0)
        dst = torch.cat(dst, dim=0)
        t = torch.cat(t, dim=0)
        raw_msg = torch.cat(raw_msg, dim=0)
        t_rel = t - self.last_update[src]
        t_enc = self.time_enc(t_rel.to(raw_msg.dtype))

        # source nodes: retrieve embeddings
        source_memory = self.memory[src]
        if self.use_src_emb_in_msg and embeddings != None:
            if src.size(0) > 0:
                curr_src, curr_src_idx = [], []
                for s_idx, s in enumerate(src):
                    if s in n_id:
                        curr_src.append(s.item())
                        curr_src_idx.append(s_idx)

                source_memory[curr_src_idx] = embeddings[assoc[curr_src]]

        # destination nodes: retrieve embeddings
        destination_memory = self.memory[dst]
        if self.use_dst_emb_in_msg and embeddings != None:
            if dst.size(0) > 0:
                curr_dst, curr_dst_idx = [], []
                for d_idx, d in enumerate(dst):
                    if d in n_id:
                        curr_dst.append(d.item())
                        curr_dst_idx.append(d_idx)
                destination_memory[curr_dst_idx] = embeddings[assoc[curr_dst]]
            
        # msg = msg_module(source_memory, destination_memory, raw_msg, t_enc)
        
        if self.use_idx_enc:
            src_enc, dst_enc = self.idx_enc(src.to(raw_msg.dtype)), self.idx_enc(dst.to(raw_msg.dtype))
            msg = msg_module(source_memory, destination_memory, raw_msg, t_enc, src_enc, dst_enc)
        else:
            msg = msg_module(source_memory, destination_memory, raw_msg, t_enc)

        return msg, t, src, dst

    def train(self, mode: bool = True):
        """Sets the module in training mode."""
        if self.training and not mode:
            # Flush message store to memory in case we just entered eval mode.
            self._update_memory(
                torch.arange(self.num_nodes, device=self.memory.device))
            self._reset_message_store()
        super().train(mode)


class PLModule(pytorch_lightning.LightningModule):
    def __init__(
        self,
        memory,
        gnn,
        node_pred,
        dataset,
        neighbor_loader,
        data,
        eval_metric,
        time_idx,
        moving_average,
        evaluator,
        val_tasks=['val', 'test'],
        lr=0.0001,
        semi_loss_weight=1.,
        weight_decay=0.,
    ):
        super().__init__()
        self.memory = memory
        self.gnn = gnn
        self.node_pred = node_pred
        self.dataset = dataset
        self.neighbor_loader = neighbor_loader
        self.data = data
        self.val_tasks = val_tasks
        self.lr = lr
        self.evaluator = evaluator

        self.train_loss = MeanMetric()
        self.val_loss = torch.nn.ModuleDict({name: MeanMetric() for name in self.val_tasks})

        self.train_metric = MeanMetric()
        self.val_metric = torch.nn.ModuleDict({name: MeanMetric() for name in self.val_tasks})

        self.assoc = torch.empty(data.num_nodes, dtype=torch.long)

        self.criterion = torch.nn.CrossEntropyLoss()

        self.eval_metric = eval_metric
        
        self.semi_loss_weight = semi_loss_weight
        self.time_idx = time_idx
        
        self.monitor_best_metric = MaxMetric()
        
        self.moving_average = moving_average
        
        self.semi_metric = MeanMetric()
        
        self.nodes = None
        self.weight_decay = weight_decay
        
    def on_train_epoch_start(self):
        self.dataset.reset_label_time()
        self.memory.reset_state()
        self.neighbor_loader.reset_state()
        self.assoc = self.assoc.to(self.device)
        
        self.dataset.dataset.label_ts_idx = self.time_idx
        
        self.moving_average.reset_state()

    def process_edges(self, src, dst, t, msg):
        if src.nelement() > 0:
            self.memory.update_state(src, dst, t, msg)
            self.neighbor_loader.insert(src, dst)
    
    def process_moving_average(self, label_srcs, labels):
        self.moving_average.update(label_srcs, labels)

    def training_step(self, batch, batch_idx, dataloader_idx=0):
        self.memory.detach()
        
        flag = False

        label_t = self.dataset.get_label_time()

        src, dst, t, msg = batch.src, batch.dst, batch.t, batch.msg

        query_t = batch.t[-1]
        
        if query_t > label_t:
            label_tuple = self.dataset.get_node_label(query_t)
            _, label_srcs, labels = (
                label_tuple[0],
                label_tuple[1].to(self.device),
                label_tuple[2].to(self.device),
            )
            
            self.process_moving_average(label_srcs, labels)

            label_t = self.dataset.get_label_time()
            
            previous_day_mask = batch.t < label_t
            self.process_edges(
                src[previous_day_mask],
                dst[previous_day_mask],
                t[previous_day_mask],
                msg[previous_day_mask],
            )
            
            nodes = torch.unique(torch.cat([src[previous_day_mask], dst[previous_day_mask]]))
            
            label_tuple = self.moving_average.get_node_label(nodes)
            
            label_srcs, labels = (
                label_tuple[0],
                label_tuple[1],
            )
            if len(label_srcs) == 0:
                return None

            label_srcs = label_srcs.to(self.device)

            src, dst, t, msg = (
                src[~previous_day_mask],
                dst[~previous_day_mask],
                t[~previous_day_mask],
                msg[~previous_day_mask],
            )
            

            n_id = label_srcs
            n_id_neighbors, mem_edge_index, e_id = self.neighbor_loader(n_id)
            self.assoc[n_id_neighbors] = torch.arange(n_id_neighbors.size(0), device=self.device)

            z, last_update = self.memory(n_id_neighbors)

            z = self.gnn(
                z,
                last_update,
                mem_edge_index,
                self.data.t[e_id].to(self.device),
                self.data.msg[e_id].to(self.device),
            )

            z = z[self.assoc[n_id]]

            pred = self.node_pred(z)

            loss = self.criterion(pred, labels.to(self.device))

            # np_pred = pred.cpu().detach().numpy()
            # np_true = labels.cpu().detach().numpy()

            # input_dict = {
            #     "y_true": np_true,
            #     "y_pred": np_pred,
            #     "eval_metric": [self.eval_metric],
            # }

            # result_dict = self.evaluator.eval(input_dict)
            # score = result_dict[self.eval_metric]

            # self.train_loss(loss)
            # self.train_metric(score)
            
            # self.process_edges(src, dst, t, msg)
            
            # self.log(
            #     "train/metric",
            #     self.train_metric,
            #     on_step=False,
            #     on_epoch=True,
            #     prog_bar=True,
            #     sync_dist=False,
            #     add_dataloader_idx=False
            # )
            # self.log(
            #     "train/loss",
            #     self.train_loss,
            #     on_step=False,
            #     on_epoch=True,
            #     prog_bar=True,
            #     sync_dist=False,
            #     add_dataloader_idx=False
            # )
        elif self.semi_loss_weight == 0:
            self.process_edges(src, dst, t, msg)
            return None
        else:
            self.process_edges(src, dst, t, msg)
            
            nodes = torch.unique(torch.cat([src, dst]))
            
            label_tuple = self.moving_average.get_node_label(nodes)
            
            label_srcs, labels = (
                label_tuple[0],
                label_tuple[1],
            )
            if len(label_srcs) == 0:
                return None

            label_srcs = label_srcs.to(self.device)
            
            n_id = label_srcs

            n_id_neighbors, mem_edge_index, e_id = self.neighbor_loader(n_id)
            self.assoc[n_id_neighbors] = torch.arange(n_id_neighbors.size(0), device=self.device)

            z, last_update = self.memory(n_id_neighbors)

            z = self.gnn(
                z,
                last_update,
                mem_edge_index,
                self.data.t[e_id].to(self.device),
                self.data.msg[e_id].to(self.device),
            )

            z = z[self.assoc[n_id]]

            pred = self.node_pred(z)

            loss = self.criterion(pred, labels.to(self.device)) * self.semi_loss_weight
            
            # np_pred = pred.cpu().detach().numpy()
            # np_true = labels.cpu().detach().numpy()

            # input_dict = {
            #     "y_true": np_true,
            #     "y_pred": np_pred,
            #     "eval_metric": [self.eval_metric],
            # }

            # result_dict = self.evaluator.eval(input_dict)
            # score = result_dict[self.eval_metric]

            # self.semi_metric(score)
            
            # self.log(
            #     "train/semi_metric",
            #     self.semi_metric,
            #     on_step=False,
            #     on_epoch=True,
            #     prog_bar=True,
            #     sync_dist=False,
            #     add_dataloader_idx=False
            # )
            
            if loss == 0:
                loss = None

        return loss

        
    def validation_step(self, batch, batch_idx, dataloader_idx=0):
        flag = False

        label_t = self.dataset.get_label_time()

        src, dst, t, msg = batch.src, batch.dst, batch.t, batch.msg

        query_t = batch.t[-1]

        if query_t > label_t:
            flag = True
            label_tuple = self.dataset.get_node_label(query_t)
            if label_tuple is None:
                return None
            _, label_srcs, labels = (
                label_tuple[0],
                label_tuple[1],
                label_tuple[2],
            )

            label_t = self.dataset.get_label_time()
            label_srcs = label_srcs.to(self.device)

            previous_day_mask = batch.t < label_t
            self.process_edges(
                src[previous_day_mask],
                dst[previous_day_mask],
                t[previous_day_mask],
                msg[previous_day_mask],
            )

            src, dst, t, msg = (
                src[~previous_day_mask],
                dst[~previous_day_mask],
                t[~previous_day_mask],
                msg[~previous_day_mask],
            )

            n_id = label_srcs
            n_id_neighbors, mem_edge_index, e_id = self.neighbor_loader(n_id)
            self.assoc[n_id_neighbors] = torch.arange(n_id_neighbors.size(0), device=self.device)

            z, last_update = self.memory(n_id_neighbors)

            z = self.gnn(
                z,
                last_update,
                mem_edge_index,
                self.data.t[e_id].to(self.device),
                self.data.msg[e_id].to(self.device),
            )

            z = z[self.assoc[n_id]]

            pred = self.node_pred(z)

            loss = self.criterion(pred, labels.to(self.device))

            np_pred = pred.cpu().detach().numpy()
            np_true = labels.cpu().detach().numpy()

            input_dict = {
                "y_true": np_true,
                "y_pred": np_pred,
                "eval_metric": [self.eval_metric],
            }

            result_dict = self.evaluator.eval(input_dict)
            score = result_dict[self.eval_metric]

            self.val_loss[self.val_tasks[dataloader_idx]](loss)
            self.val_metric[self.val_tasks[dataloader_idx]](score)
            
            self.log(
                f"{self.val_tasks[dataloader_idx]}/loss",
                self.val_loss[self.val_tasks[dataloader_idx]],
                on_step=False,
                on_epoch=True,
                prog_bar=True,
                sync_dist=False,
                add_dataloader_idx=False
            )
            self.log(
                f"{self.val_tasks[dataloader_idx]}/metric",
                self.val_metric[self.val_tasks[dataloader_idx]],
                on_step=False,
                on_epoch=True,
                prog_bar=True,
                sync_dist=False,
                add_dataloader_idx=False
            )

        self.process_edges(src, dst, t, msg)


        if flag:
            return loss
        else:
            return None
        
    def update_best_metrics(self):
        self.log_dict({
            'train/metric_best': self.train_metric.compute().item(),
            'val/metric_best': self.val_metric['val'].compute().item(),
            'test/metric_best': self.val_metric['test'].compute().item(),
        })
        
    def on_validation_epoch_end(self):
        previous_monitor_metric_value = self.monitor_best_metric.compute()
        
        optimized_metric = self.val_metric['val'].compute()
        self.monitor_best_metric.update(optimized_metric)
        current_monitor_metric_value = self.monitor_best_metric.compute()

        if current_monitor_metric_value > previous_monitor_metric_value:
            self.update_best_metrics()

    def configure_optimizers(self):
        optimizer = torch.optim.AdamW(
            params=set(self.memory.parameters()) | set(self.gnn.parameters()) | set(self.node_pred.parameters()),
            lr=self.lr,
            weight_decay=self.weight_decay,
        )

        return optimizer


class MovingAverage:
    def __init__(self, num_nodes, num_classes, window, noise_factor, mode="moving_average"):
        self.num_nodes = num_nodes
        self.num_classes = num_classes
        self.window = window
        self.average = torch.zeros(num_nodes, num_classes) # Тензор для скользящего среднего
        self.initialized = torch.zeros(num_nodes, dtype=torch.bool) # Флаг инициализации
        self.updated_nodes = torch.zeros(num_nodes, dtype=torch.bool) # Вершины с таргетом
        self.nodes_count = torch.zeros(num_nodes, dtype=torch.int) # Число увиденных таргетов для вершины
        self.noise_factor = noise_factor
        self.mode = mode
        

    def update(self, node_ids, labels):
        """
        Обновляет скользящее среднее для узлов из node_ids с метками labels.

        Параметры:
        node_ids (torch.Tensor): Индексы узлов для обновления.
        labels (torch.Tensor): Метки для соответствующих узлов.
        """
        # Помечаем узлы как обновленные
        self.updated_nodes[node_ids] = True

        # Определяем маску для уже инициализированных узлов
        mask = self.initialized[node_ids]

        # Обновляем инициализированные узлы
        if self.mode == 'historical_average':
            self.nodes_count[node_ids] += 1
            self.average[node_ids[mask]] = (
            self.average[node_ids[mask]] * (self.nodes_count[node_ids[mask]][:, None] - 1) + labels[mask]
            ) / self.nodes_count[node_ids[mask]][:, None]
        else:
            self.average[node_ids[mask]] = (
            self.average[node_ids[mask]] * (self.window - 1) + labels[mask]
            ) / self.window

        # Инициализируем новые узлы
        self.average[node_ids[~mask]] = labels[~mask]

        # Обновляем флаги инициализации
        self.initialized[node_ids] = True
        
    def reset_state(self):
        self.average = torch.zeros_like(self.average)
        self.initialized = torch.zeros_like(self.initialized)
        self.updated_nodes = torch.zeros_like(self.updated_nodes)
        self.nodes_count = torch.zeros_like(self.nodes_count)
        
    def to(self, device):
        self.average = self.average.to(device)
        self.initialized = self.initialized.to(device)
        self.updated_nodes = self.updated_nodes.to(device)
        self.nodes_count = self.nodes_count.to(device)
        
        return self

    def get_node_label(self, nodes):
        """Возвращает индексы вершин, у которых был хотя бы один таргет."""
        srcs = torch.where(self.updated_nodes)[0]
        
        srcs = srcs[torch.isin(srcs, nodes)]
        
        labels = self.average[srcs]
        
        noise = torch.rand_like(labels) * self.noise_factor
        noise = noise - noise.mean(dim=-1, keepdim=True)
        
        labels = labels + noise

        return srcs, labels

@click.command()
@click.option('--gpu_n', default=0, type=int)
@click.option('--dataset_name', default="tgbn-trade", type=str)
@click.option('--dataset_size', default=1., type=float)
@click.option('--emb_dim', default=784, type=int)
@click.option('--n_neighbours', default=25, type=int)
@click.option('--lr', default=1e-3, type=float)
@click.option('--experiment_name', default="08_04_final", type=str)
@click.option('--run_name', default="trade", type=str)
@click.option('--max_epochs', default=750, type=int)
@click.option('--patience', default=20, type=int)
@click.option('--semi_loss_weight', default=1., type=float)
@click.option('--noise_factor', default=0.01, type=float)
@click.option('--window', default=7, type=int)
@click.option('--weight_decay', default=0.1, type=float)
@click.option('--use_gradient_clip', default=True, type=bool)
@click.option('--mode', default="moving_average", type=str)
@click.option('--seed', default=42, type=int)
@click.option('--dropout', default=0.1, type=float)
@click.option('--aggr_dropout', default=0., type=float)
@click.option('--past_mem_dropout', default=0., type=float)
@click.option('--clip_value', default=0.5, type=float)
@click.option('--accumulate_grad_batches', default=1, type=int)
@click.option('--use_cpu', default=False, type=bool)
@click.option('--log_path', default="/database.db", type=str)
def train(
        gpu_n, 
        dataset_name, 
        dataset_size, 
        emb_dim, 
        n_neighbours, 
        lr, 
        experiment_name,
        run_name,
        max_epochs,
        patience,
        semi_loss_weight,
        noise_factor,
        window,
        weight_decay,
        use_gradient_clip,
        mode,
        seed,
        dropout,
        aggr_dropout,
        past_mem_dropout,
        clip_value,
        accumulate_grad_batches,
        use_cpu,
        log_path,
    ):
    pytorch_lightning.seed_everything(seed, workers=True)
    
    device = f"cuda:{gpu_n}"
    if gpu_n == -1:
        device = 'cuda'
        
    if use_cpu:
        device = 'cpu'
        # gpu_n = 0
    name = dataset_name
    dataset = PyGNodePropPredDataset(name=name, root="../../../datasets/tgb/test_repo/")
    train_mask = dataset.train_mask
    val_mask = dataset.val_mask
    test_mask = dataset.test_mask

    eval_metric = dataset.eval_metric
    num_classes = dataset.num_classes
    data = dataset.get_TemporalData()
    data = data.to(device)

    evaluator = Evaluator(name=name)

    train_data = data[train_mask]
    val_data = data[val_mask]
    test_data = data[test_mask]

    dataset_size = dataset_size
    idx = int(train_data.t.size(0) * (1 - dataset_size))
    t_threshold = train_data.t[idx].item()
    train_data = train_data[idx:]
    target_idx = np.where(dataset.dataset.label_ts > t_threshold)[0].min()
    dataset.dataset.label_ts_idx = target_idx

    # Ensure to only sample actual destination nodes as negatives.
    min_dst_idx, max_dst_idx = int(data.dst.min()), int(data.dst.max())

    batch_size = 200

    train_loader = TemporalDataLoader(train_data, batch_size=batch_size)
    val_loader = TemporalDataLoader(val_data, batch_size=batch_size)
    test_loader = TemporalDataLoader(test_data, batch_size=batch_size)

    neighbor_loader = LastNeighborLoader(data.num_nodes, size=n_neighbours, device=device)

    idx_dim = memory_dim = time_dim = embedding_dim = emb_dim

    msg_module = EncodeIndexModule(idx_dim, data.msg.size(-1), memory_dim, time_dim)

    aggregator_module = DyrepLastAggregator()

    memory = DyRepMemory(
        data.num_nodes,
        data.msg.size(-1),
        memory_dim,
        time_dim,
        idx_dim,
        message_module=msg_module,
        aggregator_module=aggregator_module,
        use_src_emb_in_msg=False,
        use_dst_emb_in_msg=True,
        memory_updater_type='gru',
        aggr_dropout=aggr_dropout,
        past_mem_dropout=past_mem_dropout,
    ).to(device)

    gnn = (
        MGraphAttentionEmbedding(
            in_channels=memory_dim,
            out_channels=embedding_dim,
            msg_dim=data.msg.size(-1),
            time_enc=memory.time_enc,
            dropout=dropout,
        )
        .to(device)
        .float()
    )

    node_pred = NodePredictor(in_dim=embedding_dim, out_dim=num_classes).to(device)

    moving_average = MovingAverage(
        num_nodes=data.num_nodes, 
        num_classes=dataset.num_classes, 
        window=window, 
        noise_factor=noise_factor,
        mode=mode,
    ).to(device)

    model = PLModule(
        memory=memory,
        gnn=gnn,
        node_pred=node_pred,
        dataset=dataset,
        neighbor_loader=neighbor_loader,
        data=data,
        eval_metric=dataset.eval_metric,
        lr=lr,
        semi_loss_weight=semi_loss_weight,
        time_idx=target_idx,
        evaluator=evaluator,
        moving_average=moving_average,
        weight_decay=weight_decay,
    )

    logger = pytorch_lightning.loggers.mlflow.MLFlowLogger(
        experiment_name=experiment_name,
        run_name=run_name,
        tracking_uri=f"sqlite:///{log_path}",
        save_dir='save_dir',
        artifact_location='artifacts/',
    )

    logger.log_hyperparams({
        'dataset_size': dataset_size,
        'semi_loss_weight': semi_loss_weight,
        'emb_dim': emb_dim,
        'n_neighbours': n_neighbours,
        'lr': lr,
        'max_epochs': max_epochs,
        'patience': patience,
        'dataset_name': dataset_name,
        'noise_factor': noise_factor,
        'window': window,
        'weight_decay': weight_decay,
        'mode': mode,
        
        'dataset_name': dataset_name,
        'use_gradient_clip': use_gradient_clip,
        'seed': seed,
        
        'dropout': dropout,
        
        'aggr_dropout': aggr_dropout,
        'past_mem_dropout': past_mem_dropout,
        'accumulate_grad_batches': accumulate_grad_batches,
    })

    model_summary = pytorch_lightning.callbacks.RichModelSummary(
        max_depth=-1,
    )

    lr_monitor = pytorch_lightning.callbacks.LearningRateMonitor(
        logging_interval='epoch',
        log_momentum=True,
    )

    # early_stopping = pytorch_lightning.callbacks.EarlyStopping(
    #   monitor = "val/metric",
    #   min_delta = 0.001,
    #   patience= patience,
    #   mode = "max",
    #   strict = True,
    #   check_finite = True,
    # )

    # callbacks = [model_summary, lr_monitor, early_stopping]
    callbacks = [model_summary, lr_monitor]
    
    devices = "auto" if gpu_n == -1 else [gpu_n]
    if use_cpu:
        devices = 1

    trainer = pytorch_lightning.Trainer(
        accelerator='gpu' if not use_cpu else 'cpu',
        devices=devices,
        log_every_n_steps=500,
        max_epochs=max_epochs,
        callbacks=callbacks,
        logger=logger,
        num_sanity_val_steps=0,
        gradient_clip_val=clip_value if use_gradient_clip else None,
        accumulate_grad_batches=accumulate_grad_batches,
    )

    trainer.fit(model, train_dataloaders=train_loader, val_dataloaders=[val_loader, test_loader])


train()
