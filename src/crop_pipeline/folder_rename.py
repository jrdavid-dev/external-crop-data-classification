"""Rename local data folders with byte verification and dependency-aware rebasing."""
import argparse
from datetime import datetime, timezone
import os
import json
from pathlib import Path

from crop_pipeline.common import save_json
from crop_pipeline import path_relocation
from crop_pipeline.windows.seasons import file_sha256

FOLDERS = {
    'data/external': 'data/source_datasets',
    'data/paoay': 'data/paoay_boundaries',
    'data/pipeline_work': 'data/pipeline_workspace',
    'data/external/collection_references_2025': 'data/source_datasets/collection_ready_references_2025',
    'data/external/crop_inventory_2025': 'data/source_datasets/crop_reference_inventory_2025',
    'data/external/dataset_audit': 'data/source_datasets/reference_audit_reports',
    'data/external/eurocrops_zenodo': 'data/source_datasets/eurocrops_original_downloads',
    'data/pipeline_work/adaptive_training': 'data/pipeline_workspace/collection_campaigns',
    'data/pipeline_work/annual_archive': 'data/pipeline_workspace/imagery_collection_records',
    'data/pipeline_work/annual_archive/adaptive_training': 'data/pipeline_workspace/imagery_collection_records/collection_campaigns',
    'data/pipeline_work/annual_tifs': 'data/pipeline_workspace/annual_sentinel2_imagery',
    'data/pipeline_work/progress': 'data/pipeline_workspace/workflow_logs',
    'data/pipeline_work/paoay': 'data/pipeline_workspace/paoay_application',
}


def destination(name):
    for old, new in sorted(FOLDERS.items(), key=lambda item: len(item[0]), reverse=True):
        if name == old or name.startswith(old + '/'):
            return new + name[len(old):]
    return name


def rename(repository):
    """Move intact folders; retain aliases until the metadata rebase is verified."""
    root = Path(repository).resolve()
    moves = {old: new for old, new in FOLDERS.items() if (root/old).exists()}
    for old, new in moves.items():
        if (root/old).is_symlink() or os.path.lexists(root/new):
            raise FileExistsError(f'Expected original folder and unused destination: {old} -> {new}')
    if not moves:
        raise ValueError('No original folders found')
    run = root/'data/storage_migrations'/datetime.now(timezone.utc).strftime('folder_names_%Y%m%dT%H%M%S%fZ')
    run.mkdir(parents=True)
    files = []
    print('Hashing data before folder renames...', flush=True)
    for parent in ('data/external', 'data/paoay', 'data/pipeline_work'):
        for folder, dirs, names in os.walk(root/parent, followlinks=False):
            for name in dirs+names:
                if (Path(folder)/name).is_symlink():
                    raise ValueError(f'Unexpected data symlink: {Path(folder)/name}')
            for name in names:
                path = Path(folder)/name
                relative = path.relative_to(root).as_posix()
                files.append({'original': relative, 'path': destination(relative),
                              'bytes': path.stat().st_size, 'sha256': file_sha256(path)})
    state = {'status': 'planned', 'moves': moves, 'files': files}
    save_json(run/'manifest.json', state)
    # Deepest first means every source still has its original parent.
    for old, new in sorted(moves.items(), key=lambda item: len(item[0]), reverse=True):
        source = root/old
        source.rename(source.with_name(Path(new).name))
    # Top-level aliases first allow historical nested paths to resolve too.
    for old, new in sorted(moves.items(), key=lambda item: len(item[0])):
        alias, target = root/old, root/new
        alias.symlink_to(os.path.relpath(target, alias.parent), target_is_directory=True)
    print(f'Verifying {len(files)} relocated files...', flush=True)
    for record in files:
        path = root/record['path']
        if path.stat().st_size != record['bytes'] or file_sha256(path) != record['sha256']:
            raise ValueError(f'Renamed file differs: {path}')
        if not (root/record['original']).samefile(path):
            raise ValueError(f'Historical path does not resolve: {record["original"]}')
    state['status'] = 'renamed_bytes_verified'
    save_json(run/'manifest.json', state)
    rebase = path_relocation.relocate(root, folder_mapping=moves)
    state['metadata_rebase'] = str(rebase)
    state['status'] = 'rebased_awaiting_validation'
    save_json(run/'manifest.json', state)
    print(f'Folder migration record: {run}', flush=True)
    return run


def finalize(run):
    """Verify rebased metadata, remove temporary aliases, and update local settings."""
    run = Path(run).resolve()
    root = run.parents[2]
    state = json.loads((run/'manifest.json').read_text())
    if state['status'] != 'rebased_awaiting_validation':
        raise ValueError('Expected a folder migration awaiting validation')
    path_relocation.finalize(state['metadata_rebase'])
    settings = root/'settings.local.json'
    if settings.exists():
        data = json.loads(settings.read_text())
        if data.get('analysis_collection') == 'adaptive_training':
            before = file_sha256(settings)
            with (run/'settings_before_collection_rename.json').open('xb') as backup:
                backup.write(settings.read_bytes())
            data['analysis_collection'] = 'collection_campaigns'
            save_json(settings, data)
            state['settings_collection_rename'] = {
                'before_sha256': before, 'sha256': file_sha256(settings)}
    state['status'] = 'verified_aliases_removed'
    save_json(run/'manifest.json', state)
    return run


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repository', type=Path, default=Path.cwd())
    parser.add_argument('--finalize', type=Path, help='Finalize a validated folder migration')
    args = parser.parse_args()
    if args.finalize:
        finalize(args.finalize)
    else:
        rename(args.repository)
