### GNNposID
import sys
import os
os.environ['CUDA_LAUNCH_BLOCKING'] = "1"

import random
import numpy as np
from tqdm import tqdm
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import ResGatedGraphConv, SAGEConv, GATConv
from torch_geometric.data import DataLoader
from torch_geometric.data import Batch
import matplotlib.pyplot as plt
from time import time

sys.path.append("C:/Users/Administrator/PycharmProjects/position-id-gnn")
from src.utils.helpers import read_json, save_json, avg_lst

class GNNposID_GAT(nn.Module):
    def __init__(self, in_dim, hidden_dim, out_dim,
                 num_layers, dropout, edge_attr_dim=None,
                 use_known_onehot=True, known_onehot_dim=None,
                 heads=4):
        """
        Multi-layer Graph Attention Network (GAT).
        - edge_attr_dim: ignored (GATConv does not use edge features directly)
        - use_known_onehot: whether the forward expects known one-hot appended to x
        - known_onehot_dim: when using known one-hot, pass the size (==num_classes)
        - heads: number of attention heads
        """
        super().__init__()
        self.use_known_onehot = use_known_onehot
        self.dropout = dropout
        first_in = in_dim
        if use_known_onehot:
            first_in += known_onehot_dim
        self.input_lin = nn.Linear(first_in, hidden_dim)
        self.convs = nn.ModuleList()
        for i in range(num_layers): self.convs.append(GATConv(hidden_dim, hidden_dim // heads, heads=heads, dropout=dropout))
        self.mlp = nn.Sequential(nn.Linear(hidden_dim, hidden_dim // 2),nn.ReLU(),nn.Dropout(self.dropout),nn.Linear(hidden_dim // 2, out_dim))

    def forward(self, data: Batch):
        x, edge_index = data.x, data.edge_index
        x = self.input_lin(x)
        x = F.relu(x)
        for conv in self.convs:
            x_res = x
            x = conv(x, edge_index)   # GAT ignores edge_attr
            x = F.relu(x + x_res)     # residual + nonlinearity
            x = F.dropout(x, p=self.dropout, training=self.training)
        out = self.mlp(x)
        return out

class GNNposIDResGAT(nn.Module):
    def __init__(self, in_dim, hidden_dim, out_dim,
                 num_layers, dropout, edge_attr_dim=3,
                 use_known_onehot=True, known_onehot_dim=None):
        """
        ResGated Graph Conv network.
        - edge_attr_dim: dimension of edge_attr passed from Data.edge_attr (set to None if not used)
        - use_known_onehot: whether the forward expects known one-hot appended to x
        - known_onehot_dim: when using known one-hot, pass the size (==num_classes)
        """
        super().__init__()
        self.use_known_onehot = use_known_onehot
        self.dropout = dropout
        first_in = in_dim
        if use_known_onehot:
            first_in += known_onehot_dim
        self.input_lin = nn.Linear(first_in, hidden_dim)
        self.input_lin = nn.Linear(first_in, hidden_dim)
        self.convs = nn.ModuleList()
        for i in range(num_layers):
            self.convs.append(ResGatedGraphConv(hidden_dim, hidden_dim, edge_dim=edge_attr_dim))
        self.mlp = nn.Sequential(nn.Linear(hidden_dim, hidden_dim // 2),nn.ReLU(),nn.Dropout(self.dropout),nn.Linear(hidden_dim // 2, out_dim))

    def forward(self, data: Batch):
        x, edge_index = data.x, data.edge_index
        edge_attr = getattr(data, "edge_attr", None)
        x = self.input_lin(x)
        x = F.relu(x)
        for conv in self.convs:
            x_res = x
            if edge_attr is not None:
                x = conv(x, edge_index, edge_attr)
            else:
                x = conv(x, edge_index)
            x = F.relu(x + x_res)   # residual connect + nonlinearity
            x = F.dropout(x, p=self.dropout, training=self.training)
        out = self.mlp(x)   # logits per node
        return out
    
class GNNposIDSAGE(nn.Module):
    def __init__(self, in_dim, hidden_dim, out_dim,
                 num_layers, dropout,
                 use_known_onehot=True, known_onehot_dim=None):
        """
        GraphSAGE-based GNN.
        - Does not use edge_attr (SAGEConv ignores it).
        - Same structure as ResGated version (residual, dropout, MLP).
        """
        super().__init__()
        self.use_known_onehot = use_known_onehot
        self.dropout = dropout
        first_in = in_dim
        if use_known_onehot:
            first_in += known_onehot_dim
        self.input_lin = nn.Linear(first_in, hidden_dim)
        self.convs = nn.ModuleList()
        for i in range(num_layers):
            self.convs.append(SAGEConv(hidden_dim, hidden_dim))
        self.mlp = nn.Sequential(nn.Linear(hidden_dim, hidden_dim // 2),nn.ReLU(),nn.Dropout(self.dropout),nn.Linear(hidden_dim // 2, out_dim))

    def forward(self, data: Batch):
        x, edge_index = data.x, data.edge_index
        x = self.input_lin(x)
        x = F.relu(x)
        for conv in self.convs:
            x_res = x
            x = conv(x, edge_index)
            x = F.relu(x + x_res)  
            x = F.dropout(x, p=self.dropout, training=self.training)
        out = self.mlp(x)   
        return out

def inject_known_roles(batch, known_prob, out_dim):
    """
    Randomly reveals a fraction of known node roles and injects them as one-hot features.
    Dynamically handles batch.x size.
    """
    device = batch.x.device
    N = batch.x.shape[0]
    mask_known = (torch.rand(N, device=device) < known_prob) & (batch.y >= 0) & (batch.y < out_dim)
    known_oh = torch.zeros((N, out_dim), device=device)
    idxs = mask_known.nonzero(as_tuple=False).view(-1)
    if idxs.numel() > 0:
        known_oh[idxs, batch.y[idxs]] = 1.0
    batch.x = torch.cat([batch.x[:, :2], known_oh], dim=1)
    return batch

def compute_node_loss_and_acc(logits, labels):
    device = logits.device
    valid_mask = (labels != -1) & (labels < logits.shape[1])
    if valid_mask.sum() == 0:
        return None, None, 0
    logits_v = logits[valid_mask]
    labels_v = labels[valid_mask]
    loss = F.cross_entropy(logits_v, labels_v)
    preds = logits_v.argmax(dim=1)
    acc = (preds == labels_v).float().mean().item()
    return loss, acc, int(valid_mask.sum().item())

def train_model(model, train_dl, valid_dl, test_dl,adjust_learning_rate,
                in_dim, out_dim, epochs, lr, weight_decay,device,
                model_path="checkpoints", outputs_path="checkpoints", model_name="model", forced_known_prob=None):
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    best_val_acc = 0.0
    best_val_loss = 100000.0
    best_val_acc_state = None
    best_val_loss_state = None
    train_history = []
    for epoch in range(1, epochs + 1):
        st = time()
        lr = adjust_learning_rate(optimizer, epoch)
        if forced_known_prob is not None: known_prob = forced_known_prob
        else: known_prob = random.random() * 0.8
        model.train()
        running_loss = 0.0
        running_acc = 0.0
        total_nodes = 0

        pbar = tqdm(train_dl, desc=f"Epoch {epoch} (known_prob={known_prob:.2f}) - learning rate = {lr}", leave=False)
        for batch in pbar:
            batch = batch.to(device)
            coords = batch.x[:, :in_dim].clone()   # assume first two columns are coords
            batch.x = coords
            batch = inject_known_roles(batch, known_prob, out_dim)

            optimizer.zero_grad()
            logits = model(batch)  # [total_nodes, out_dim]
            loss_info = compute_node_loss_and_acc(logits, batch.y.to(device))
            if loss_info[0] is None:
                continue

            loss, acc, n_valid = loss_info
            loss.backward()
            optimizer.step()

            running_loss += float(loss.item()) * n_valid
            running_acc += acc * n_valid
            total_nodes += n_valid

            pbar.set_postfix({
                "loss": f"{running_loss / (total_nodes+1e-8):.4f}",
                "acc": f"{running_acc / (total_nodes+1e-8):.4f}"
            })

        # epoch train metrics
        epoch_loss = running_loss / (total_nodes + 1e-8)
        epoch_acc = running_acc / (total_nodes + 1e-8)

        # validation
        val_loss, val_acc = evaluate(model, valid_dl, out_dim, in_dim, device, known_prob=0.0)
        duration = time() - st
        print(f"Epoch {epoch:02d}/{epochs} | train_loss={epoch_loss:.4f} train_acc={epoch_acc:.4f} || val_loss={val_loss:.4f} val_acc={val_acc:.4f} || took: {duration:.2f}s")

        # track best validation model
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_val_acc_state = model.state_dict()
            torch.save(best_val_acc_state, os.path.join(model_path, f"{model_name}_best_acc.pt"))
            print(f"✅ Saved new best val model based on accuracy (epoch {epoch}, val_acc={val_acc:.4f})")

        # track best training model
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_val_loss_state = model.state_dict()
            torch.save(best_val_loss_state, os.path.join(model_path, f"{model_name}_best_loss.pt"))
            print(f"✅ Saved new best train model based on loss (epoch {epoch}, val_loss={val_loss:.4f})")

        train_history.append({'epoch': epoch, 'train_loss': epoch_loss, 'train_acc': epoch_acc, 'val_acc': val_acc, 'val_loss': val_loss})
        save_json(train_history, f"{outputs_path}/{model_name}.json")
    # finalize (load best val model by default)
    if best_val_loss_state is not None: model.load_state_dict(best_val_loss_state)
    else: model.load_state_dict(best_val_acc_state)

    if test_dl is not None:
        test_loss, test_acc = evaluate(model, test_dl, out_dim, in_dim, device, known_prob=0.0)
        print(f"Test | loss={test_loss:.4f} acc={test_acc:.4f}")

    return model, train_history


def evaluate(model, loader, out_dim, in_dim, device, known_prob=0.0):
    """
    Evaluate model on loader. If known_prob>0.0, we inject known roles with that probability.
    """
    model.eval()
    total_loss = 0.0
    total_acc = 0.0
    total_nodes = 0
    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device)
            if batch.edge_attr is not None:
                batch.edge_attr = batch.edge_attr.to(device)
            # restore coords only
            coords = batch.x[:, :in_dim].clone()
            batch.x = coords
            if known_prob > 0.0:
                batch = inject_known_roles(batch, known_prob, out_dim)
            else:
                # append zeros for known-onehot
                N = batch.x.size(0)
                zeros = torch.zeros((N, out_dim), device=batch.x.device)
                batch.x = torch.cat([batch.x, zeros], dim=1)
            batch = batch.to(device)

            logits = model(batch)
            loss_info = compute_node_loss_and_acc(logits, batch.y.to(device))
            if loss_info[0] is None:
                continue
            loss, acc, n_valid = loss_info
            total_loss += float(loss.item()) * n_valid
            total_acc += acc * n_valid
            total_nodes += n_valid

    if total_nodes == 0:
        return 0.0, 0.0
    return total_loss / total_nodes, total_acc / total_nodes

def count_total_parameters(model):
    total = sum(p.numel() for p in model.parameters())
    print("="*50)
    print(f"📊 Total Parameters in Model: {total:,}".center(50))
    print("="*50)

def plot_training_curves(train_history):
    epochs = [h['epoch'] for h in train_history]

    train_loss = [h['train_loss'] for h in train_history]
    val_loss = [h['val_loss'] for h in train_history]
    train_acc = [h['train_acc'] for h in train_history]
    val_acc = [h['val_acc'] for h in train_history]

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # Loss curve
    axes[0].plot(epochs, train_loss, label='Train Loss', marker='o')
    axes[0].plot(epochs, val_loss, label='Val Loss', marker='o')
    axes[0].set_title("Loss per Epoch")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].legend()
    axes[0].grid(True, linestyle="--", alpha=0.6)

    # Accuracy curve
    axes[1].plot(epochs, train_acc, label='Train Acc', marker='o')
    axes[1].plot(epochs, val_acc, label='Val Acc', marker='o')
    axes[1].set_title("Accuracy per Epoch")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].legend()
    axes[1].grid(True, linestyle="--", alpha=0.6)

    plt.tight_layout()
    plt.show()
