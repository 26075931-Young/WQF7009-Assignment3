"""Download the original dataset and official weights; preserve existing files."""
from pathlib import Path
import urllib.request
import zipfile
import hashlib
import json
from datetime import date

ROOT = Path(__file__).resolve().parent
WORK = ROOT / 'work'
WORK.mkdir(exist_ok=True)
DATA = ROOT / 'data'
DATA.mkdir(exist_ok=True)
DATASET_URL = 'https://www.kaggle.com/api/v1/datasets/download/paultimothymooney/chest-xray-pneumonia'
WEIGHTS_URL = 'https://download.pytorch.org/models/vgg16-397923af.pth'
EXPECTED_WEIGHTS = '397923af8e79cdbb6a7127f12361acd7a2f83e06b05044ddf496e83de57a5bf0'

def download(url, destination):
    if destination.exists():
        print('Using existing', destination.name, flush=True)
        return
    temporary = destination.with_suffix(destination.suffix + '.part')
    with urllib.request.urlopen(url, timeout=120) as response, temporary.open('wb') as out:
        while chunk := response.read(4 * 1024 * 1024):
            out.write(chunk)
    temporary.replace(destination)
    print('Downloaded', destination.name, flush=True)

def main():
    archive = WORK / 'chest-xray-pneumonia.zip'
    weights = WORK / 'vgg16-397923af.pth'
    download(DATASET_URL, archive)
    download(WEIGHTS_URL, weights)
    with weights.open('rb') as f:
        assert hashlib.file_digest(f, 'sha256').hexdigest() == EXPECTED_WEIGHTS
    with zipfile.ZipFile(archive) as z:
        selected = []
        for name in z.namelist():
            parts = name.split('/')
            if (len(parts) == 4 and parts[0] == 'chest_xray'
                and parts[1] in ('train','val','test')
                and parts[2] in ('NORMAL','PNEUMONIA')
                and parts[3].lower().endswith(('.jpeg','.jpg','.png'))):
                selected.append(name)
        if len(selected) < 5000:
            raise ValueError('Unexpected archive layout; inspect the dataset before extracting.')
        for name in selected:
            destination = DATA.joinpath(*name.split('/')[1:])
            destination.parent.mkdir(parents=True, exist_ok=True)
            if not destination.exists():
                destination.write_bytes(z.read(name))
    (WORK/'download_record.json').write_text(json.dumps({
        'access_date':date.today().isoformat(), 'source':DATASET_URL,
        'canonical_image_count':len(selected), 'weight_sha256':EXPECTED_WEIGHTS
    },indent=2))
    print('Canonical images:', len(selected), flush=True)

if __name__ == '__main__':
    main()
