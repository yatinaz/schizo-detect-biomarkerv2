#!/usr/bin/env python3
"""
Convert COBRE dataset (raw NITRC download) to BIDS layout.

Usage
-----
  python scripts/convert_cobre_to_bids.py \\
      --cobre_dir  /path/to/cobre_raw   \\
      --pheno_csv  /path/to/cobre_model_group.csv \\
      --out_dir    cobre_bids

After conversion the output is ready to plug into the v5_multisite
training pipeline with:
    label_col = 'diagnosis'
    label_map = {'CONTROL': 0, 'SCHZ': 1}
    site      = 'cobre'

COBRE raw structure (after extracting the NITRC .tgz)
------------------------------------------------------
  {cobre_dir}/
    {subject_id}/               e.g. 0040000
      session_1/
        anat_1/                 T1-weighted anatomical
          *.nii.gz
        rest_1/                 Resting-state BOLD
          *.nii.gz

Phenotypic CSV columns (varies slightly across releases):
  Subject_ID  |  Subject Type (Patient/Control)  |  sz (1/0)
  age         |  Gender                           |  ...

The script auto-detects whichever column layout is present.
"""

import sys
import argparse
import json
import shutil
from pathlib import Path
import csv

# ── Ensure UTF-8 output on Windows ──────────────────────────────────────────
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
if hasattr(sys.stderr, 'reconfigure'):
    sys.stderr.reconfigure(encoding='utf-8', errors='replace')

PROJECT_ROOT = Path(__file__).parent.parent


# ---------------------------------------------------------------------------
# Phenotypic CSV parsing
# ---------------------------------------------------------------------------

def _read_pheno(pheno_csv: Path) -> dict:
    """
    Parse COBRE phenotypic CSV into {subject_id: {'diagnosis': 'SCHZ'|'CONTROL',
                                                   'age': str, 'sex': str}}.

    Handles two common column layouts:
      A) Subject_ID, Subject Type (Patient/Control), age, Gender
      B) Subject_ID, sz (1/0), age, Gender
    """
    records = {}
    with open(pheno_csv, newline='', encoding='utf-8-sig') as f:
        reader = csv.DictReader(f)
        cols = reader.fieldnames
        print(f'  Phenotypic CSV columns: {cols}')

        for row in reader:
            # ── Subject ID ────────────────────────────────────────────────
            sid = None
            for c in ('Subject_ID', 'SubjectID', 'subject_id', 'ID', 'id'):
                if c in row and row[c].strip():
                    sid = row[c].strip().lstrip('0')   # strip leading zeros
                    break
            if sid is None:
                continue

            # ── Diagnosis ─────────────────────────────────────────────────
            diag = None

            # Layout A: 'Subject Type' = 'Patient' or 'Control'
            for c in ('Subject Type', 'SubjectType', 'subject_type',
                      'Type', 'Diagnosis', 'diagnosis'):
                if c in row:
                    val = row[c].strip().lower()
                    if val in ('patient', 'schizophrenia', 'sz', '1'):
                        diag = 'SCHZ'
                    elif val in ('control', 'healthy', 'hc', '0'):
                        diag = 'CONTROL'
                    break

            # Layout B: 'sz' column (1=patient, 0=control)
            if diag is None and 'sz' in row:
                diag = 'SCHZ' if row['sz'].strip() == '1' else 'CONTROL'

            if diag is None:
                print(f'  Warning: could not determine diagnosis for {sid}, skipping')
                continue

            # ── Demographics ──────────────────────────────────────────────
            age = 'n/a'
            for c in ('Age', 'age', 'AGE'):
                if c in row and row[c].strip():
                    age = row[c].strip()
                    break

            sex = 'n/a'
            for c in ('Gender', 'gender', 'Sex', 'sex'):
                if c in row and row[c].strip():
                    raw = row[c].strip().upper()
                    sex = 'M' if raw.startswith('M') else ('F' if raw.startswith('F') else 'n/a')
                    break

            records[sid] = {'diagnosis': diag, 'age': age, 'sex': sex}

    return records


# ---------------------------------------------------------------------------
# NIfTI file discovery
# ---------------------------------------------------------------------------

def _find_nifti(subject_dir: Path, session: str = 'session_1') -> dict:
    """
    Locate REST and ANAT NIfTI files under a COBRE subject directory.

    Returns {'rest': Path | None, 'anat': Path | None}
    """
    sess_dir = subject_dir / session
    if not sess_dir.exists():
        # Try without session level
        sess_dir = subject_dir

    result = {'rest': None, 'anat': None}

    # REST: look in rest_1/, rest/, func/
    for rest_subdir in ('rest_1', 'rest', 'func'):
        d = sess_dir / rest_subdir
        if d.exists():
            niftis = sorted(d.glob('*.nii.gz'))
            if niftis:
                result['rest'] = niftis[0]
                break

    # ANAT: look in anat_1/, anat/, T1/
    for anat_subdir in ('anat_1', 'anat', 'T1'):
        d = sess_dir / anat_subdir
        if d.exists():
            niftis = sorted(d.glob('*.nii.gz'))
            if niftis:
                result['anat'] = niftis[0]
                break

    return result


# ---------------------------------------------------------------------------
# Main conversion
# ---------------------------------------------------------------------------

def convert(cobre_dir: Path, pheno_csv: Path, out_dir: Path,
            copy: bool = True, dry_run: bool = False):
    """
    Convert COBRE raw download to BIDS layout.

    Args:
        cobre_dir:  Root of extracted COBRE archive
        pheno_csv:  Path to phenotypic CSV (e.g., cobre_model_group.csv)
        out_dir:    Output BIDS directory (created if absent)
        copy:       If True copy files; if False create symlinks (saves space)
        dry_run:    If True print plan without writing anything
    """
    if dry_run:
        print('[DRY RUN] No files will be written.')

    # ── Load phenotypic data ───────────────────────────────────────────────
    print(f'\nReading phenotypic data from {pheno_csv}...')
    pheno = _read_pheno(pheno_csv)
    n_schz = sum(1 for v in pheno.values() if v['diagnosis'] == 'SCHZ')
    n_ctrl = sum(1 for v in pheno.values() if v['diagnosis'] == 'CONTROL')
    print(f'  Found {len(pheno)} subjects  (SCHZ={n_schz}, CONTROL={n_ctrl})')

    # ── Enumerate subject directories ─────────────────────────────────────
    subject_dirs = sorted([
        d for d in cobre_dir.iterdir()
        if d.is_dir() and not d.name.startswith('.')
    ])
    print(f'\nFound {len(subject_dirs)} directories under {cobre_dir}')

    # ── Create output directory structure ─────────────────────────────────
    if not dry_run:
        out_dir.mkdir(parents=True, exist_ok=True)

    # ── dataset_description.json ──────────────────────────────────────────
    desc = {
        'Name':        'COBRE',
        'BIDSVersion': '1.6.0',
        'DatasetType': 'raw',
        'License':     'CC0',
        'Authors':     ['Vince Calhoun', 'COBRE Consortium'],
        'ReferencesAndLinks': [
            'https://fcon_1000.projects.nitrc.org/indi/retro/cobre.html',
            'Aine CJ et al. (2017). Multimodal Neuroimaging in Schizophrenia. '
            'Front. Neurosci. 11:453. doi:10.3389/fnins.2017.00453',
        ],
        'DatasetDOI': '10.1093/gigascience/gix004',
    }
    if not dry_run:
        with open(out_dir / 'dataset_description.json', 'w') as f:
            json.dump(desc, f, indent=2)

    # ── Convert subjects ───────────────────────────────────────────────────
    participants_rows = []
    n_ok = 0
    n_skip_no_pheno = 0
    n_skip_no_rest = 0

    for subj_dir in subject_dirs:
        raw_id = subj_dir.name.strip()
        # Normalise: strip leading zeros, try exact and stripped match
        stripped = raw_id.lstrip('0')

        info = pheno.get(stripped) or pheno.get(raw_id)
        if info is None:
            print(f'  Skip {raw_id}: no phenotypic data')
            n_skip_no_pheno += 1
            continue

        files = _find_nifti(subj_dir)
        if files['rest'] is None:
            print(f'  Skip {raw_id}: no REST NIfTI found')
            n_skip_no_rest += 1
            continue

        # BIDS subject ID: pad to 7 digits (matches COBRE convention)
        bids_id = f'sub-{raw_id.zfill(7)}'
        func_dir = out_dir / bids_id / 'func'
        anat_dir = out_dir / bids_id / 'anat'

        if not dry_run:
            func_dir.mkdir(parents=True, exist_ok=True)

        rest_dst = func_dir / f'{bids_id}_task-rest_bold.nii.gz'
        if not dry_run:
            if copy:
                shutil.copy2(files['rest'], rest_dst)
            else:
                if rest_dst.exists():
                    rest_dst.unlink()
                rest_dst.symlink_to(files['rest'].resolve())

        if files['anat'] is not None and not dry_run:
            anat_dir.mkdir(parents=True, exist_ok=True)
            anat_dst = anat_dir / f'{bids_id}_T1w.nii.gz'
            if copy:
                shutil.copy2(files['anat'], anat_dst)
            else:
                if anat_dst.exists():
                    anat_dst.unlink()
                anat_dst.symlink_to(files['anat'].resolve())

        participants_rows.append({
            'participant_id': bids_id,
            'diagnosis':      info['diagnosis'],
            'age':            info['age'],
            'sex':            info['sex'],
        })
        n_ok += 1
        print(f'  OK {bids_id}  ({info["diagnosis"]})')

    # ── participants.tsv ──────────────────────────────────────────────────
    if not dry_run and participants_rows:
        tsv_path = out_dir / 'participants.tsv'
        with open(tsv_path, 'w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=['participant_id','diagnosis','age','sex'],
                                    delimiter='\t')
            writer.writeheader()
            writer.writerows(participants_rows)
        print(f'\n  participants.tsv written: {tsv_path}')

    # ── Summary ───────────────────────────────────────────────────────────
    converted_schz = sum(1 for r in participants_rows if r['diagnosis'] == 'SCHZ')
    converted_ctrl = sum(1 for r in participants_rows if r['diagnosis'] == 'CONTROL')

    print(f'\n{"="*60}')
    print(f'COBRE -> BIDS conversion {"(DRY RUN) " if dry_run else ""}complete')
    print(f'{"="*60}')
    print(f'  Converted : {n_ok}  (SCHZ={converted_schz}, CONTROL={converted_ctrl})')
    print(f'  Skipped (no pheno)  : {n_skip_no_pheno}')
    print(f'  Skipped (no REST)   : {n_skip_no_rest}')
    if not dry_run:
        print(f'  Output BIDS dir     : {out_dir.resolve()}')
    print()
    print('To use in v5_multisite, add to DATASET_CONFIGS:')
    print('''  {
      "dir":       "<project_root>/cobre_bids",
      "label_col": "diagnosis",
      "label_map": {"CONTROL": 0, "SCHZ": 1},
      "site":      "cobre",
  }''')


# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description='Convert COBRE NITRC download to BIDS',
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument('--cobre_dir', required=True,
                        help='Root directory of extracted COBRE archive')
    parser.add_argument('--pheno_csv', required=True,
                        help='Phenotypic CSV file (cobre_model_group.csv or similar)')
    parser.add_argument('--out_dir',
                        default=str(PROJECT_ROOT / 'cobre_bids'),
                        help='Output BIDS directory (default: <project>/cobre_bids)')
    parser.add_argument('--symlink', action='store_true',
                        help='Create symlinks instead of copying (saves ~15 GB)')
    parser.add_argument('--dry_run', action='store_true',
                        help='Print conversion plan without writing files')
    args = parser.parse_args()

    convert(
        cobre_dir=Path(args.cobre_dir),
        pheno_csv=Path(args.pheno_csv),
        out_dir=Path(args.out_dir),
        copy=not args.symlink,
        dry_run=args.dry_run,
    )


if __name__ == '__main__':
    main()
