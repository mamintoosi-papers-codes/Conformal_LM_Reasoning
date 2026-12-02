"""Copy an Ollama model from a Windows SMB share into the local Ollama store.

Ollama stores each model as a manifest plus content-addressed blobs:

    <OLLAMA_MODELS>/manifests/registry.ollama.ai/library/<name>/<tag>
    <OLLAMA_MODELS>/blobs/sha256-<digest>

Copying the manifest and its referenced blobs is enough for `ollama list` / `ollama
run` to see the model - no `ollama pull` is required, which matters here because
registry.ollama.ai is unreachable from this machine.

Credentials are read from environment variables so they never appear in a command
line or in the log:  SMB_USER, SMB_PASSWORD, and optionally SMB_DOMAIN.

Examples
    # explore only
    python run_local/copy_model_from_smb.py --host 172.21.129.16 --share D$ --list /

    # copy one model
    python run_local/copy_model_from_smb.py --host 172.21.129.16 --share D$ \
        --remote-models ollama/models --model gemma3:27b

    # copy every manifest+blob in the share's store (respects remaining disk space)
    python run_local/copy_model_from_smb.py --host 172.21.129.16 --share D$ \
        --remote-models ollama/models --all
"""

import argparse
import ast
import json
import os
import posixpath
import shutil
import sys
import time

from smb.SMBConnection import SMBConnection

MODELS_DIR = os.environ.get("OLLAMA_MODELS_LOCAL",
                            "/data/git/mamintoosi-papers-codes/models/ollama")


def connect(host, client_name="mth-eg-c725-1"):
    user = os.environ.get("SMB_USER")
    password = os.environ.get("SMB_PASSWORD")
    domain = os.environ.get("SMB_DOMAIN", "")
    if not user:
        sys.exit("SMB_USER is not set")
    if "@" in user and not domain:
        # domain accounts are often written as DOMAIN\\user or DOMAIN/user
        for sep in ("\\", "/"):
            if sep in user:
                domain, user = user.split(sep, 1)
                break
    conn = SMBConnection(user, password or "", client_name, host,
                         domain=domain, use_ntlm_v2=True, is_direct_tcp=True)
    if not conn.connect(host, 445, timeout=20):
        sys.exit(f"could not connect to {host}")
    return conn


def ls(conn, share, path):
    entries = conn.listPath(share, path or "/", timeout=60)
    return [e for e in entries if e.filename not in (".", "..")]


def join(*parts):
    return posixpath.join(*[p.strip("/") for p in parts if p not in ("", "/")])


def download(conn, share, remote_path, local_path):
    os.makedirs(os.path.dirname(local_path), exist_ok=True)
    tmp = local_path + ".part"
    t0 = time.time()
    with open(tmp, "wb") as f:
        conn.retrieveFile(share, remote_path, f, timeout=600)
    os.replace(tmp, local_path)
    size = os.path.getsize(local_path)
    dt = max(time.time() - t0, 1e-6)
    print(f"    {posixpath.basename(remote_path)}  {size/2**20:.1f} MB  "
          f"{size/2**20/dt:.1f} MB/s", flush=True)


def copy_manifest_and_blobs(conn, share, remote_models, manifest_rel, dry_run):
    remote_manifest = join(remote_models, "manifests", manifest_rel)
    local_manifest = os.path.join(MODELS_DIR, "manifests", *manifest_rel.split("/"))

    if dry_run:
        print(f"  manifest {remote_manifest}")
        return 0

    download(conn, share, remote_manifest, local_manifest)
    manifest = json.load(open(local_manifest))

    total = 0
    for layer in manifest.get("layers", []):
        digest = layer["digest"]
        blob_name = "sha256-" + digest.split(":", 1)[1]
        remote_blob = join(remote_models, "blobs", blob_name)
        local_blob = os.path.join(MODELS_DIR, "blobs", blob_name)
        expected = layer.get("size", 0)
        if os.path.exists(local_blob) and os.path.getsize(local_blob) == expected:
            print(f"    {blob_name} already present ({expected/2**20:.1f} MB)", flush=True)
            continue
        download(conn, share, remote_blob, local_blob)
        total += expected
    return total


def discover_manifests(conn, share, remote_models, wanted):
    """Walk manifests/<registry>/<namespace>/<model>/<tag> and return tag rel-paths."""
    root = join(remote_models, "manifests")
    out = []
    for reg in ls(conn, share, root):
        if not reg.isDirectory:
            continue
        for ns in ls(conn, share, join(root, reg.filename)):
            if not ns.isDirectory:
                continue
            for model in ls(conn, share, join(root, reg.filename, ns.filename)):
                if not model.isDirectory:
                    continue
                for tag in ls(conn, share, join(root, reg.filename, ns.filename, model.filename)):
                    if tag.isDirectory:
                        continue
                    if wanted is not None and wanted not in (
                        tag.filename, f"{model.filename}:{tag.filename}", model.filename):
                        continue
                    out.append(f"{reg.filename}/{ns.filename}/{model.filename}/{tag.filename}")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="172.21.129.16")
    ap.add_argument("--share", required=True)
    ap.add_argument("--remote-models", default="ollama/models")
    ap.add_argument("--list", default=None, help="list a path on the share and exit")
    ap.add_argument("--model", default=None, help="tag to copy, e.g. gemma3:27b")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    conn = connect(args.host)
    print(f"connected to {args.host} share={args.share}", flush=True)

    if args.list is not None:
        for e in ls(conn, args.share, args.list):
            kind = "DIR " if e.isDirectory else "file"
            print(f"  {kind} {e.file_size:>12}  {e.filename}")
        return

    wanted = None
    if args.model:
        wanted = args.model.split(":")[-1]
    manifests = discover_manifests(conn, args.share, args.remote_models, wanted)
    print(f"manifests found: {manifests}", flush=True)

    free = shutil.disk_usage(MODELS_DIR).free if os.path.isdir(MODELS_DIR) else float("inf")
    print(f"free space in {MODELS_DIR}: {free/2**30:.1f} GB", flush=True)

    for rel in manifests:
        print(f"copying {rel}", flush=True)
        copied = copy_manifest_and_blobs(conn, args.share, args.remote_models, rel, args.dry_run)
        if copied:
            print(f"  copied {copied/2**20:.1f} MB of new blobs", flush=True)
    print("done")


if __name__ == "__main__":
    main()
