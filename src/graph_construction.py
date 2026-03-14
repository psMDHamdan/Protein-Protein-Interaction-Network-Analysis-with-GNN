import pandas as pd
import networkx as nx
import numpy as np
import os
import random
from tqdm import tqdm

def construct_graph():
    """
    Loads interaction data, filters it, and prepares positive and negative samples.
    """
    data_dir = "data"
    ppi_file = os.path.join(data_dir, "511145_ppi.txt")
    features_file = os.path.join(data_dir, "protein_features.csv")
    
    if not os.path.exists(ppi_file) or not os.path.exists(features_file):
        print("Error: Interaction file or features file not found.")
        return

    # Load PPI data
    # Format: protein1 protein2 combined_score
    print("Loading PPI data...")
    ppi_df = pd.read_csv(ppi_file, sep=" ")

    # Filter by confidence score (e.g., > 400 for medium confidence)
    # STRING scores are 0-1000
    ppi_df = ppi_df[ppi_df['combined_score'] >= 400]
    print(f"Filtered interactions: {len(ppi_df)}")

    # Load features to get the set of available proteins
    features_df = pd.read_csv(features_file)
    valid_proteins = set(features_df['protein_id'])
    print(f"Number of valid proteins with features: {len(valid_proteins)}")

    # Filter interactions to only include proteins we have features for
    ppi_df = ppi_df[ppi_df['protein1'].astype(str).isin(valid_proteins) & 
                    ppi_df['protein2'].astype(str).isin(valid_proteins)]
    print(f"Interactions with available features: {len(ppi_df)}")

    # Create NetworkX graph
    G = nx.Graph()
    for _, row in ppi_df.iterrows():
        G.add_edge(row['protein1'], row['protein2'])
    
    print(f"Graph nodes: {G.number_of_nodes()}, edges: {G.number_of_edges()}")

    # Positive samples (edges)
    pos_edges = list(G.edges())
    
    # Negative sampling
    # We need roughly as many negative samples as positive ones
    print("Generating negative samples...")
    neg_edges = []
    nodes = list(G.nodes())
    num_neg = len(pos_edges)
    
    while len(neg_edges) < num_neg:
        u = random.choice(nodes)
        v = random.choice(nodes)
        if u != v and not G.has_edge(u, v):
            neg_edges.append((u, v))
    
    # Save datasets
    # Combined dataset for training: (node1, node2, label)
    pos_df = pd.DataFrame(pos_edges, columns=['node1', 'node2'])
    pos_df['label'] = 1
    
    neg_df = pd.DataFrame(neg_edges, columns=['node1', 'node2'])
    neg_df['label'] = 0
    
    dataset_df = pd.concat([pos_df, neg_df]).sample(frac=1).reset_index(drop=True)
    
    # Train/Val/Test split (80/10/10)
    train_end = int(0.8 * len(dataset_df))
    val_end = int(0.9 * len(dataset_df))
    
    train_df = dataset_df.iloc[:train_end]
    val_df = dataset_df.iloc[train_end:val_end]
    test_df = dataset_df.iloc[val_end:]
    
    train_df.to_csv(os.path.join(data_dir, "train_edges.csv"), index=False)
    val_df.to_csv(os.path.join(data_dir, "val_edges.csv"), index=False)
    test_df.to_csv(os.path.join(data_dir, "test_edges.csv"), index=False)
    
    print(f"Datasets saved: Train={len(train_df)}, Val={len(val_df)}, Test={len(test_df)}")

if __name__ == "__main__":
    construct_graph()
