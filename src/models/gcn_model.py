from tqdm import tqdm

import torch
import torch.nn.functional as F
from torch_geometric.nn import GCNConv


class BasicGCN(torch.nn.Module):
    def __init__(self, in_dim=2, hidden_dim=64, out_dim=16, dropout=0.3):
        super(BasicGCN, self).__init__()
        self.conv1 = GCNConv(in_dim, hidden_dim)
        self.conv2 = GCNConv(hidden_dim, hidden_dim)
        self.lin = torch.nn.Linear(hidden_dim, out_dim)
        self.dropout = dropout

    def forward(self, data):
        x, edge_index = data.x, data.edge_index
        x = self.conv1(x, edge_index)
        x = F.relu(x)
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = self.conv2(x, edge_index)
        x = F.relu(x)
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = self.lin(x)   # logits for 16 classes
        return x

def train_model(model, train_loader, val_loader, num_epochs=50, lr=1e-3, device="cpu"):
    model = model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    criterion = torch.nn.CrossEntropyLoss()

    for epoch in range(1, num_epochs + 1):
        # ---- TRAIN ----
        model.train()
        train_loss, correct, total = 0, 0, 0
        pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{num_epochs} [Train]", leave=False)
        for batch in pbar:
            batch = batch.to(device)
            optimizer.zero_grad()
            out = model(batch)                       # [N, num_classes]
            mask = batch.y != -1                     # ignore ball nodes
            if mask.sum() == 0:                      # skip empty batches
                continue
            loss = criterion(out[mask], batch.y[mask])
            loss.backward()
            optimizer.step()

            train_loss += loss.item() * mask.sum().item()
            preds = out[mask].argmax(dim=-1)
            correct += (preds == batch.y[mask]).sum().item()
            total += mask.sum().item()

            pbar.set_postfix({"loss": f"{loss.item():.4f}"})

        train_loss /= max(total, 1)
        train_acc = correct / max(total, 1)

        # ---- VALIDATION ----
        model.eval()
        val_loss, correct, total = 0, 0, 0
        with torch.no_grad():
            for batch in val_loader:
                batch = batch.to(device)
                out = model(batch)
                mask = batch.y != -1
                if mask.sum() == 0:
                    continue
                loss = criterion(out[mask], batch.y[mask])

                val_loss += loss.item() * mask.sum().item()
                preds = out[mask].argmax(dim=-1)
                correct += (preds == batch.y[mask]).sum().item()
                total += mask.sum().item()

        val_loss /= max(total, 1)
        val_acc = correct / max(total, 1)
        print(f"Epoch {epoch:03d}/{num_epochs} | Train Loss: {train_loss:.4f} Acc: {train_acc:.4f}  | Val Loss: {val_loss:.4f} Acc: {val_acc:.4f}")
