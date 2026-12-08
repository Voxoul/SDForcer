import os
import re
import argparse
import tarfile
from concurrent.futures import ThreadPoolExecutor
from tqdm import tqdm
import pandas as pd
import huggingface_hub
from utils import get_file_hash


def add_args(parser: argparse.ArgumentParser):
    pass


def get_metadata(**kwargs):
    metadata = pd.read_csv("hf://datasets/JeffreyXiang/TRELLIS-500K/HSSD.csv")
    return metadata
        

def download(metadata, output_dir, **kwargs):    
    os.makedirs(os.path.join(output_dir, 'raw'), exist_ok=True)

    # check login
    try:
        huggingface_hub.whoami()
    except:
        print("\033[93m")
        print("Haven't logged in to the Hugging Face Hub.")
        print("Visit https://huggingface.co/settings/tokens to get a token.")
        print("\033[0m")
        huggingface_hub.login()
        
    try:
        huggingface_hub.hf_hub_download(repo_id="hssd/hssd-models", filename="README.md", repo_type="dataset")
    except:
        print("\033[93m")
        print("Error downloading HSSD dataset.")
        print("Check if you have access to the HSSD dataset.")
        print("Visit https://huggingface.co/datasets/hssd/hssd-models for more information")
        print("\033[0m")
    
    downloaded = {}
    metadata = metadata.set_index("file_identifier")

    from concurrent.futures import as_completed

    def worker(instance: str) -> tuple:
        try:
            huggingface_hub.hf_hub_download(repo_id="hssd/hssd-models", filename=instance, repo_type="dataset", local_dir=os.path.join(output_dir, 'raw'))
            sha256 = get_file_hash(os.path.join(output_dir, 'raw', instance))
            return (instance, sha256)
        except Exception as e:
            print(f"Error extracting for {instance}: {e}")
            return (instance, None)

    with ThreadPoolExecutor(max_workers=os.cpu_count()) as executor:
        futures = [executor.submit(worker, instance) for instance in metadata.index]

        for future in tqdm(as_completed(futures), total=len(futures), desc="Downloading"):
            instance, sha256 = future.result()
            if sha256 is not None:
                if sha256 == metadata.loc[instance, "sha256"]:
                    downloaded[sha256] = os.path.join('raw', instance)
                else:
                    print(f"Error downloading {instance}: sha256s do not match")

    return pd.DataFrame(downloaded.items(), columns=['sha256', 'local_path'])


def foreach_instance(metadata, output_dir, func, max_workers=None, desc='Processing objects', no_file=False) -> pd.DataFrame:
    import os
    from concurrent.futures import ThreadPoolExecutor, as_completed
    from tqdm import tqdm

    # load metadata
    metadata = metadata.to_dict('records')

    # processing objects
    max_workers = max_workers or os.cpu_count()

    def worker(metadatum):
        try:
            sha256 = metadatum['sha256']
            if no_file:
                record = func(None, metadatum)
            else:
                local_path = metadatum['local_path']
                file = os.path.join(output_dir, local_path)
                record = func(file, metadatum)
            return record
        except Exception as e:
            print(f"Error processing object {sha256}: {e}")
            return None

    records = []
    try:
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            # Submit all tasks and get futures
            futures = [executor.submit(worker, metadatum) for metadatum in metadata]

            # Process completed tasks with progress bar
            for future in tqdm(as_completed(futures), total=len(futures), desc=desc):
                record = future.result()
                if record is not None:
                    records.append(record)
    except Exception as e:
        print(f"Error happened during processing: {e}")

    return pd.DataFrame.from_records(records)
