import pandas as pd
from Bio import SeqIO
from Bio.SeqUtils.ProtParam import ProteinAnalysis
from tqdm import tqdm
import os

def parse_sequences(fasta_file):
    """
    Parses protein sequences from a FASTA file and returns a list of dictionaries.
    """
    data = []
    print(f"Parsing sequences from {fasta_file}...")
    for record in tqdm(SeqIO.parse(fasta_file, "fasta")):
        # STRING IDs are often like '511145.b0001'
        protein_id = record.id
        sequence = str(record.seq)
        
        # Basic features using Biopython
        try:
            analysis = ProteinAnalysis(sequence)
            mw = analysis.molecular_weight()
            pi = analysis.isoelectric_point()
            # Hydrophobicity (Gravy)
            gravy = analysis.gravy()
            # Amino acid composition (simplified to counts)
            aa_comp = analysis.count_amino_acids()
            
            feat = {
                "protein_id": protein_id,
                "sequence": sequence,
                "mw": mw,
                "pi": pi,
                "gravy": gravy,
                **aa_comp
            }
            data.append(feat)
        except Exception as e:
            # Some sequences might have invalid characters for Biopython
            # e.g., 'X', 'B', 'Z'
            print(f"Skipping {protein_id} due to analysis error: {e}")
            
    return pd.DataFrame(data)

def process_features():
    """
    Parses the downloaded sequence data and saves basic features to a CSV.
    """
    data_dir = "data"
    fasta_file = os.path.join(data_dir, "511145_seq.fa")
    output_file = os.path.join(data_dir, "protein_features.csv")

    if not os.path.exists(fasta_file):
        print(f"Error: FASTA file {fasta_file} not found. Run data_collection.py first.")
        return

    df_features = parse_sequences(fasta_file)
    df_features.to_csv(output_file, index=False)
    print(f"Protein features saved to {output_file}")

if __name__ == "__main__":
    process_features()
