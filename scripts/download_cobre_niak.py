#!/usr/bin/env python3
"""
Download COBRE (NIAK 0.17 preprocessed) from Figshare and convert to BIDS.

Source  : https://figshare.com/articles/dataset/4197885
Access  : No login required (CC-BY 4.0)
Size    : ~657 MB  (146 subjects × ~4.5 MB each)
Content : 4D NIfTI BOLD volumes, 150 volumes, 6mm iso, MNI space
          + phenotypic_data.tsv.gz with Subject_Type (Patient/Control)

Output BIDS layout
------------------
  cobre_bids/
    dataset_description.json
    participants.tsv          (participant_id, diagnosis, age, sex)
    sub-XXXXXXX/
      func/
        sub-XXXXXXX_task-rest_bold.nii.gz

NOTE: These NIfTIs are NIAK-preprocessed (motion-corrected, normalised to
MNI, bandpass-filtered 0.01–0.1 Hz). They are NOT raw BOLD.  Our
AALPreprocessor can still extract ROI timeseries and FC features from them —
the bandpass filter is idempotent on already-filtered data.

Usage
-----
  python scripts/download_cobre_niak.py --out_dir cobre_bids
  python scripts/download_cobre_niak.py --out_dir cobre_bids --symlink
  python scripts/download_cobre_niak.py --out_dir cobre_bids --dry_run
"""

import sys
import argparse
import gzip
import io
import json
import shutil
import urllib.request
import urllib.error
from pathlib import Path
import csv

# ── UTF-8 on Windows ────────────────────────────────────────────────────────
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
if hasattr(sys.stderr, 'reconfigure'):
    sys.stderr.reconfigure(encoding='utf-8', errors='replace')

PROJECT_ROOT = Path(__file__).parent.parent

# ---------------------------------------------------------------------------
# Figshare article
# ---------------------------------------------------------------------------
FIGSHARE_ARTICLE_ID = 4197885
FIGSHARE_FILES_API  = f'https://api.figshare.com/v2/articles/{FIGSHARE_ARTICLE_ID}/files'


def _fetch_json(url: str) -> object:
    with urllib.request.urlopen(url, timeout=30) as r:
        return json.loads(r.read().decode())


def _fetch_all_files(article_id: int) -> list:
    """Fetch all files for a Figshare article, handling pagination."""
    all_files = []
    page = 1
    while True:
        url = (f'https://api.figshare.com/v2/articles/{article_id}/files'
               f'?page={page}&page_size=100')
        batch = _fetch_json(url)
        if not batch:
            break
        all_files.extend(batch)
        if len(batch) < 100:
            break
        page += 1
    return all_files


def _download_file(url: str, dest: Path, desc: str = '', retries: int = 3):
    """Download url → dest with a simple progress indicator."""
    for attempt in range(1, retries + 1):
        try:
            with urllib.request.urlopen(url, timeout=120) as r:
                total = int(r.headers.get('Content-Length', 0))
                dest.parent.mkdir(parents=True, exist_ok=True)
                with open(dest, 'wb') as f:
                    downloaded = 0
                    block = 1 << 16   # 64 KB
                    while True:
                        chunk = r.read(block)
                        if not chunk:
                            break
                        f.write(chunk)
                        downloaded += len(chunk)
                        if total:
                            pct = downloaded * 100 // total
                            print(f'\r    {desc}  {pct}%   ', end='', flush=True)
            print()
            return
        except (urllib.error.URLError, TimeoutError) as e:
            if attempt < retries:
                print(f'\n    Retry {attempt}/{retries}: {e}')
            else:
                raise RuntimeError(f'Failed to download {url}: {e}') from e


# ---------------------------------------------------------------------------
# Phenotypic parsing
# ---------------------------------------------------------------------------

def _parse_pheno(tsv_gz_bytes: bytes) -> dict:
    """
    Parse phenotypic_data.tsv.gz → {subject_id: {diagnosis, age, sex}}.

    Diagnosis column: 'Subject_Type' with values 'Patient' or 'Control'.
    Also handles 'subject_type', 'diagnosis', 'Dx', 'sz'.
    """
    with gzip.open(io.BytesIO(tsv_gz_bytes), 'rt', encoding='utf-8') as f:
        reader = csv.DictReader(f, delimiter='\t')
        cols = reader.fieldnames or []
        print(f'  Phenotypic columns: {cols}')
        records = {}
        for row in reader:
            # ── subject ID ───────────────────────────────────────────────
            sid = None
            for c in ('Subject_ID', 'SubjectID', 'subject_id', 'ID', 'subject'):
                if c in row and row[c].strip():
                    sid = row[c].strip()
                    break
            if not sid:
                continue

            # ── diagnosis ────────────────────────────────────────────────
            diag = None
            for c in ('Subject_Type', 'Subject Type', 'subject_type', 'SubjectType',
                      'Diagnosis', 'diagnosis', 'Type'):
                if c in row:
                    v = row[c].strip().lower()
                    if v in ('patient', 'schizophrenia', '1'):
                        diag = 'SCHZ'
                    elif v in ('control', 'healthy', '0'):
                        diag = 'CONTROL'
                    break
            if diag is None and 'sz' in row:
                diag = 'SCHZ' if row['sz'].strip() == '1' else 'CONTROL'
            if diag is None:
                continue

            age = 'n/a'
            for c in ('Age', 'age', 'AGE'):
                if c in row and row[c].strip():
                    age = row[c].strip()
                    break

            sex = 'n/a'
            for c in ('Gender', 'gender', 'Sex', 'sex'):
                if c in row and row[c].strip():
                    r = row[c].strip().upper()
                    sex = 'M' if r.startswith('M') else ('F' if r.startswith('F') else 'n/a')
                    break

            records[sid] = {'diagnosis': diag, 'age': age, 'sex': sex}

    return records


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description='Download COBRE NIAK-preprocessed from Figshare → BIDS',
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument('--out_dir',
                        default=str(PROJECT_ROOT / 'cobre_bids'),
                        help='Output BIDS directory (default: <project>/cobre_bids)')
    parser.add_argument('--cache_dir',
                        default=str(PROJECT_ROOT / 'cobre_niak_raw'),
                        help='Directory to cache downloaded raw files '
                             '(default: <project>/cobre_niak_raw)')
    parser.add_argument('--symlink', action='store_true',
                        help='Symlink NIfTIs from cache into BIDS instead of copying')
    parser.add_argument('--dry_run', action='store_true',
                        help='Print plan without downloading or writing')
    args = parser.parse_args()

    out_dir   = Path(args.out_dir)
    cache_dir = Path(args.cache_dir)

    if args.dry_run:
        print('[DRY RUN] No files will be written or downloaded.\n')

    # ── Step 1: Fetch file list from Figshare API ─────────────────────────
    print(f'Fetching file list from Figshare article {FIGSHARE_ARTICLE_ID}...')
    all_files = _fetch_all_files(FIGSHARE_ARTICLE_ID)
    print(f'  {len(all_files)} files listed')

    nifti_files   = {f['name']: f for f in all_files if f['name'].endswith('.nii.gz')}
    pheno_entries = {f['name']: f for f in all_files
                     if f['name'] == 'phenotypic_data.tsv.gz'}

    if not pheno_entries:
        # Fallback: look for any .tsv.gz that might be phenotypic
        pheno_entries = {f['name']: f for f in all_files
                         if 'phenotypic' in f['name'].lower()}

    print(f'  NIfTI files : {len(nifti_files)}')
    print(f'  Pheno files : {list(pheno_entries.keys())}')

    # ── Step 2: Download phenotypic file ─────────────────────────────────
    pheno_name, pheno_meta = next(iter(pheno_entries.items()))
    pheno_cache = cache_dir / pheno_name

    if not args.dry_run:
        if pheno_cache.exists():
            print(f'\nPheno already cached: {pheno_cache}')
        else:
            print(f'\nDownloading {pheno_name}...')
            _download_file(pheno_meta['download_url'], pheno_cache, pheno_name)

        with open(pheno_cache, 'rb') as f:
            pheno_bytes = f.read()
        pheno = _parse_pheno(pheno_bytes)
    else:
        pheno = {}

    if not args.dry_run:
        n_schz = sum(1 for v in pheno.values() if v['diagnosis'] == 'SCHZ')
        n_ctrl = sum(1 for v in pheno.values() if v['diagnosis'] == 'CONTROL')
        print(f'  Parsed {len(pheno)} subjects (SCHZ={n_schz}, CONTROL={n_ctrl})')

    # ── Step 3: Download NIfTI files ──────────────────────────────────────
    print(f'\nDownloading {len(nifti_files)} NIfTI files to {cache_dir}...')
    print(f'  Total size: ~{len(nifti_files) * 4.5:.0f} MB')

    if not args.dry_run:
        cache_dir.mkdir(parents=True, exist_ok=True)
        for i, (name, meta) in enumerate(sorted(nifti_files.items()), 1):
            dest = cache_dir / name
            if dest.exists():
                print(f'  [{i:3d}/{len(nifti_files)}] {name}  (cached)')
                continue
            print(f'  [{i:3d}/{len(nifti_files)}] {name}')
            _download_file(meta['download_url'], dest, name)

    # ── Step 4: Build BIDS structure ──────────────────────────────────────
    print(f'\nBuilding BIDS layout at {out_dir}...')

    if not args.dry_run:
        out_dir.mkdir(parents=True, exist_ok=True)

        # dataset_description.json
        desc = {
            'Name':        'COBRE (NIAK 0.17 preprocessed)',
            'BIDSVersion': '1.6.0',
            'DatasetType': 'derivative',
            'License':     'CC-BY-4.0',
            'Authors':     ['Vince Calhoun', 'SIMEXP Lab (NIAK preprocessing)'],
            'Preprocessing': (
                'NIAK 0.17: slice-timing correction, motion correction, '
                'spatial normalisation (MNI 6mm iso), bandpass 0.01-0.1 Hz, '
                'CompCor denoising'
            ),
            'OriginalSource': 'https://figshare.com/articles/dataset/4197885',
            'ReferencesAndLinks': [
                'https://fcon_1000.projects.nitrc.org/indi/retro/cobre.html',
                'Aine CJ et al. (2017). Front. Neurosci. 11:453.',
            ],
        }
        with open(out_dir / 'dataset_description.json', 'w') as f:
            json.dump(desc, f, indent=2)

    participants_rows = []
    n_ok = n_skip = 0

    for name in sorted(nifti_files.keys()):
        # Extract subject ID: fmri_0040113.nii.gz → 0040113
        raw_id = name.replace('fmri_', '').replace('.nii.gz', '')
        stripped = raw_id.lstrip('0')

        if not args.dry_run:
            info = pheno.get(raw_id) or pheno.get(stripped)
            if info is None:
                print(f'  Skip {raw_id}: not in phenotypic data')
                n_skip += 1
                continue

            bids_id = f'sub-{raw_id}'
            func_dir = out_dir / bids_id / 'func'
            func_dir.mkdir(parents=True, exist_ok=True)

            src  = cache_dir / name
            dst  = func_dir / f'{bids_id}_task-rest_bold.nii.gz'
            if args.symlink:
                if dst.exists() or dst.is_symlink():
                    dst.unlink()
                dst.symlink_to(src.resolve())
            else:
                shutil.copy2(src, dst)

            participants_rows.append({
                'participant_id': bids_id,
                'diagnosis':      info['diagnosis'],
                'age':            info['age'],
                'sex':            info['sex'],
            })
            n_ok += 1
        else:
            print(f'  Would create: sub-{raw_id}/func/sub-{raw_id}_task-rest_bold.nii.gz')

    # participants.tsv
    if not args.dry_run and participants_rows:
        with open(out_dir / 'participants.tsv', 'w', newline='', encoding='utf-8') as f:
            w = csv.DictWriter(f, fieldnames=['participant_id','diagnosis','age','sex'],
                               delimiter='\t')
            w.writeheader()
            w.writerows(participants_rows)

    # ── Summary ───────────────────────────────────────────────────────────
    converted_schz = sum(1 for r in participants_rows if r['diagnosis'] == 'SCHZ')
    converted_ctrl = sum(1 for r in participants_rows if r['diagnosis'] == 'CONTROL')

    print(f'\n{"="*60}')
    print(f'COBRE NIAK download + BIDS conversion complete')
    print(f'{"="*60}')
    if not args.dry_run:
        print(f'  Converted : {n_ok}  (SCHZ={converted_schz}, CONTROL={converted_ctrl})')
        print(f'  Skipped   : {n_skip}')
        print(f'  BIDS dir  : {out_dir.resolve()}')
    print()
    print('Add to v5_multisite DATASET_CONFIGS_REST_ONLY:')
    print(f'''  {{
      "dir":       "{out_dir.resolve()}",
      "label_col": "diagnosis",
      "label_map": {{"CONTROL": 0, "SCHZ": 1}},
      "site":      "cobre",
  }}''')
    print()
    print('NOTE: Data is NIAK-preprocessed (6mm MNI, bandpass already applied).')
    print('      AALPreprocessor will run ROI extraction + FC on top of this.')


if __name__ == '__main__':
    main()
