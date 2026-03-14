import torch
import pandas as pd
import numpy as np
import os
from torch_geometric.data import Data
from sklearn.preprocessing import StandardScaler
from model import PPI_GNN
from torch.utils.data import DataLoader
from sklearn.metrics import roc_auc_score, average_precision_score
from tqdm import tqdm

def prepare_data():
    """
    Loads data and prepares PyTorch Geometric objects.
    """
    data_dir = "data"
    features_df = pd.read_csv(os.path.join(data_dir, "protein_features.csv"))
    train_df = pd.read_csv(os.path.join(data_dir, "train_edges.csv"))
    val_df = pd.read_csv(os.path.join(data_dir, "val_edges.csv"))
    test_df = pd.read_csv(os.path.join(data_dir, "test_edges.csv"))

    # Map protein IDs to indices
    protein_ids = features_df['protein_id'].tolist()
    id_map = {pid: i for i, pid in enumerate(protein_ids)}
    num_nodes = len(protein_ids)

    # Node features
    # Exclude non-feature columns
    feature_cols = [c for c in features_df.columns if c not in ['protein_id', 'sequence']]
    x = features_df[feature_cols].values
    
    # Scale features
    scaler = StandardScaler()
    x = scaler.fit_transform(x)
    x = torch.tensor(x, dtype=torch.float)

    # Edges for message passing (context graph)
    # We use all positive edges from the train set as the message passing edges
    # For a realistic link prediction task, we shouldn't use val/test edges here
    train_pos = train_df[train_df['label'] == 1]
    edge_index = torch.tensor([
        [id_map[row['node1']] for _, row in train_pos.iterrows()],
        [id_map[row['node2']] for _, row in train_pos.iterrows()]
    ], dtype=torch.long)
    
    # Make it undirected
    edge_index = torch.cat([edge_index, edge_index.flip(0)], dim=-1)

    def get_link_data(df):
        edge_label_index = torch.tensor([
            [id_map[row['node1']] for _, row in df.iterrows()],
            [id_map[row['node2']] for _, row in df.iterrows()]
        ], dtype=torch.long)
        edge_label = torch.tensor(df['label'].values, dtype=torch.float)
        return edge_label_index, edge_label

    train_label_index, train_label = get_link_data(train_df)
    val_label_index, val_label = get_link_data(val_df)
    test_label_index, test_label = get_link_data(test_df)

    return x, edge_index, train_label_index, train_label, val_label_index, val_label, test_label_index, test_label

def train():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    x, edge_index, train_idx, train_y, val_idx, val_y, test_idx, test_y = prepare_data()
    
    x = x.to(device)
    edge_index = edge_index.to(device)
    train_idx, train_y = train_idx.to(device), train_y.to(device)
    val_idx, val_y = val_idx.to(device), val_y.to(device)
    
    model = PPI_GNN(x.size(1), 64, 32).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    criterion = torch.nn.BCEWithLogitsLoss()

    best_val_auc = 0
    for epoch in range(1, 101):
        model.train()
        optimizer.zero_grad()
        out = model(x, edge_index, train_idx)
        loss = criterion(out, train_y)
        loss.backward()
        optimizer.step()

        if epoch % 10 == 0:
            model.eval()
            with torch.no_grad():
                val_out = model(x, edge_index, val_idx)
                val_loss = criterion(val_out, val_y)
                
                # Metrics
                y_true = val_y.cpu().numpy()
                y_pred = torch.sigmoid(val_out).cpu().numpy()
                auc = roc_auc_score(y_true, y_pred)
                ap = average_precision_score(y_true, y_pred)
                
                print(f"Epoch {epoch:03d}, Loss: {loss:.4f}, Val Loss: {val_loss:.4f}, Val AUC: {auc:.4f}, Val AP: {ap:.4f}")
                
                if auc > best_val_auc:
                    best_val_auc = auc
                    torch.save(model.state_of_dict(), "data/ppi_gnn_model.pt") if hasattr(model, 'state_of_dict') else torch.save(model.state_dict(), "data/ppi_gnn_model.pt")

    print(f"Training complete. Best Val AUC: {best_val_auc:.4f}")

if __name__ == "__main__":
    train()
