import torch
import pandas as pd
import numpy as np
import os
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import roc_curve, precision_recall_curve, roc_auc_score, average_precision_score
from sklearn.manifold import TSNE
from model import PPI_GNN
from train import prepare_data

def evaluate():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    x, edge_index, _, _, _, _, test_idx, test_y = prepare_data()
    
    x = x.to(device)
    edge_index = edge_index.to(device)
    test_idx = test_idx.to(device)
    
    # Load model
    model = PPI_GNN(x.size(1), 64, 32).to(device)
    model.load_state_dict(torch.load("data/ppi_gnn_model.pt"))
    model.eval()
    
    with torch.no_grad():
        # Get predictions
        test_out = model(x, edge_index, test_idx)
        y_true = test_y.numpy()
        y_scores = torch.sigmoid(test_out).cpu().numpy()
        
        # Get node embeddings for visualization
        z = model.encode(x, edge_index).cpu().numpy()
        
    # 1. Performance Metrics
    auc = roc_auc_score(y_true, y_scores)
    ap = average_precision_score(y_true, y_scores)
    print(f"Test AUC: {auc:.4f}, Test AP: {ap:.4f}")
    
    # 2. Plot ROC and PR curves
    fpr, tpr, _ = roc_curve(y_true, y_scores)
    precision, recall, _ = precision_recall_curve(y_true, y_scores)
    
    plt.figure(figsize=(12, 5))
    
    plt.subplot(1, 2, 1)
    plt.plot(fpr, tpr, label=f"ROC curve (AUC = {auc:.2f})")
    plt.plot([0, 1], [0, 1], 'k--')
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('Receiver Operating Characteristic')
    plt.legend()
    
    plt.subplot(1, 2, 2)
    plt.plot(recall, precision, label=f"PR curve (AP = {ap:.2f})")
    plt.xlabel('Recall')
    plt.ylabel('Precision')
    plt.title('Precision-Recall Curve')
    plt.legend()
    
    plt.tight_layout()
    plt.savefig("data/performance_curves.png")
    print("Performance curves saved to data/performance_curves.png")
    
    # 3. Embedding Visualization (t-SNE)
    print("Running t-SNE visualization...")
    tsne = TSNE(n_components=2, random_state=42)
    z_embedded = tsne.fit_transform(z)
    
    plt.figure(figsize=(8, 8))
    plt.scatter(z_embedded[:, 0], z_embedded[:, 1], alpha=0.5, s=10)
    plt.title('t-SNE Visualization of Protein Embeddings')
    plt.xlabel('t-SNE dimension 1')
    plt.ylabel('t-SNE dimension 2')
    plt.savefig("data/embedding_tsne.png")
    print("Embedding visualization saved to data/embedding_tsne.png")

if __name__ == "__main__":
    evaluate()
