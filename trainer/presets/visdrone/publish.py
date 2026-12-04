"""Publish immutable preset with AWS CLI; payload verified before manifest is visible."""
import argparse
import json
from pathlib import Path
import subprocess
from prepare import digest


def publish(root, bucket, prefix, profile):
    def aws(*args):
        return subprocess.check_output(['aws', '--profile', profile, *args], text=True)
    manifest = json.loads((root / 'manifest.json').read_text())
    existing = json.loads(aws('s3api', 'list-objects-v2', '--bucket', bucket, '--prefix', prefix))
    if any(o['Key'] == prefix + 'manifest.json' for o in existing.get('Contents', [])):
        raise ValueError('published version already exists; choose a new version')
    for entry in manifest['files']:
        path = root / entry['name']
        if digest(path) != entry['sha256'] or path.stat().st_size != entry['size_bytes']:
            raise ValueError(f"local file changed: {entry['name']}")
        aws('s3', 'cp', str(path), f"s3://{bucket}/{prefix}{entry['name']}", '--only-show-errors',
            '--checksum-algorithm', 'SHA256', '--metadata', f"sha256={entry['sha256']}")
        head = json.loads(aws('s3api', 'head-object', '--bucket', bucket, '--key', prefix + entry['name']))
        if head['ContentLength'] != entry['size_bytes'] or head['Metadata'].get('sha256') != entry['sha256']:
            raise ValueError(f"S3 verification failed: {entry['name']}")
        print('verified', entry['name'], entry['size_bytes'], flush=True)
    aws('s3api', 'put-object', '--bucket', bucket, '--key', prefix + 'manifest.json', '--body', str(root / 'manifest.json'),
        '--content-type', 'application/json', '--if-none-match', '*', '--checksum-algorithm', 'SHA256')
    print('published', f's3://{bucket}/{prefix}manifest.json', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--bucket', required=True)
    parser.add_argument('--prefix', default='datasets/yolo26n-visdrone/v1/')
    parser.add_argument('--profile', default='devoops')
    args = parser.parse_args()
    publish(args.root, args.bucket, args.prefix, args.profile)
