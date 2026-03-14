import os
import requests
import gzip
import shutil
from tqdm import tqdm

def download_file(url, filename):
    """Downloads a file from a given URL with a progress bar."""
    response = requests.get(url, stream=True)
    total_size = int(response.headers.get('content-length', 0))
    block_size = 1024
    
    with open(filename, 'wb') as f, tqdm(
        desc=filename,
        total=total_size,
        unit='iB',
        unit_scale=True,
        unit_divisor=1024,
    ) as bar:
        for data in response.iter_content(block_size):
            size = f.write(data)
            bar.update(size)

def extract_gzip(input_file, output_file):
    """Extracts a .gz file."""
    with gzip.open(input_file, 'rb') as f_in:
        with open(output_file, 'wb') as f_out:
            shutil.copyfileobj(f_in, f_out)
    print(f"Extracted {input_file} to {output_file}")

def collect_data(organism_id="511145", version="v12.0"):
    """
    Downloads PPI physical links and protein sequences for a given organism from STRING.
    E. coli K12 taxon ID: 511145
    """
    data_dir = "data"
    os.makedirs(data_dir, exist_ok=True)

    # URLs for STRING data
    ppi_url = f"https://stringdb-downloads.org/download/protein.physical.links.{version}/{organism_id}.protein.physical.links.{version}.txt.gz"
    seq_url = f"https://stringdb-downloads.org/download/protein.sequences.{version}/{organism_id}.protein.sequences.{version}.fa.gz"

    ppi_gz = os.path.join(data_dir, f"{organism_id}_ppi.txt.gz")
    seq_gz = os.path.join(data_dir, f"{organism_id}_seq.fa.gz")
    
    ppi_txt = os.path.join(data_dir, f"{organism_id}_ppi.txt")
    seq_fa = os.path.join(data_dir, f"{organism_id}_seq.fa")

    print(f"Downloading PPI interactions from {ppi_url}...")
    download_file(ppi_url, ppi_gz)
    extract_gzip(ppi_gz, ppi_txt)

    print(f"Downloading protein sequences from {seq_url}...")
    download_file(seq_url, seq_gz)
    extract_gzip(seq_gz, seq_fa)

    # Remove gz files to save space
    os.remove(ppi_gz)
    os.remove(seq_gz)
    print("Data collection complete.")

if __name__ == "__main__":
    collect_data()
