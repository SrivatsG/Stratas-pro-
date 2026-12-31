"""Object storage. Local folder for development and tests, any S3-compatible service in production.

The original video is written once and never modified; derived artifacts live under a separate
prefix. In S3 mode the browser uploads straight to the bucket through a presigned URL, so video
bytes never pass through the API process. In local mode the API hands out a signed link to its
own upload route, which is the stand-in for that presigned URL.
"""

from __future__ import annotations

import hashlib
import shutil
from contextlib import contextmanager
from pathlib import Path
from typing import BinaryIO, Iterator, Protocol

from .config import Settings
from .security import signed_query

CHUNK = 1024 * 1024
LIBRARY = "library/"       # keys of videos read in place from settings.library_dir


def source_key(workspace_id: str, match_id: str, asset_id: str, filename: str) -> str:
    suffix = Path(filename).suffix.lower()[:10]
    return f"workspaces/{workspace_id}/matches/{match_id}/source/{asset_id}{suffix}"


def library_key(filename: str) -> str:
    return LIBRARY + filename


def artifact_key(workspace_id: str, match_id: str, run_id: str, name: str) -> str:
    return f"workspaces/{workspace_id}/matches/{match_id}/runs/{run_id}/{name}"


def match_prefix(workspace_id: str, match_id: str) -> str:
    return f"workspaces/{workspace_id}/matches/{match_id}/"


class Storage(Protocol):
    backend: str

    def upload_target(self, key: str, asset_id: str, content_type: str | None) -> dict: ...
    def media_url(self, key: str, asset_id: str) -> str: ...
    def exists(self, key: str) -> bool: ...
    def size(self, key: str) -> int: ...
    def put_file(self, key: str, path: Path) -> None: ...
    def put_bytes(self, key: str, data: bytes) -> None: ...
    def read_bytes(self, key: str) -> bytes: ...
    def read_head(self, key: str, n: int) -> bytes: ...
    def delete_key(self, key: str) -> None: ...
    def local_copy(self, key: str, work_dir: Path): ...
    def delete_prefix(self, prefix: str) -> int: ...


class LocalStorage:
    backend = "local"

    def __init__(self, settings: Settings):
        self.root = Path(settings.storage_dir)
        self.root.mkdir(parents=True, exist_ok=True)
        self.settings = settings

    def path(self, key: str) -> Path:
        root = self.root
        if key.startswith(LIBRARY):
            if self.settings.library_dir is None:
                raise ValueError("PB_LIBRARY_DIR is not set, so videos kept in that folder cannot be read")
            root, key = Path(self.settings.library_dir), key[len(LIBRARY):]
        path = (root / key).resolve()
        if root.resolve() not in path.parents:
            raise ValueError("storage key escapes the storage folder")
        return path

    def writable(self, key: str) -> Path:
        """Library videos belong to the person who keeps them there: the app reads them and nothing else."""
        if key.startswith(LIBRARY):
            raise ValueError("videos in the library folder are read-only")
        return self.path(key)

    def upload_target(self, key: str, asset_id: str, content_type: str | None) -> dict:
        query = signed_query(self.settings.secret_key, "upload", asset_id, self.settings.url_ttl_seconds)
        headers = {"Content-Type": content_type} if content_type else {}
        return {"method": "PUT", "url": f"{self.settings.public_url}/api/v1/uploads/{asset_id}?{query}", "headers": headers}

    def media_url(self, key: str, asset_id: str) -> str:
        query = signed_query(self.settings.secret_key, "media", asset_id, self.settings.url_ttl_seconds)
        return f"{self.settings.public_url}/api/v1/media/{asset_id}?{query}"

    def exists(self, key: str) -> bool:
        return self.path(key).is_file()

    def size(self, key: str) -> int:
        return self.path(key).stat().st_size

    def write_stream(self, key: str, chunks: Iterator[bytes], limit: int) -> int:
        """Write an upload to a temporary file and move it into place only when complete."""
        path = self.writable(key)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".part")
        total = 0
        try:
            with tmp.open("wb") as out:
                for chunk in chunks:
                    total += len(chunk)
                    if total > limit:
                        raise ValueError("upload is larger than the allowed size")
                    out.write(chunk)
            tmp.replace(path)
        finally:
            tmp.unlink(missing_ok=True)
        return total

    def put_file(self, key: str, path: Path) -> None:
        target = self.writable(key)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, target)

    def put_bytes(self, key: str, data: bytes) -> None:
        target = self.writable(key)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)

    def read_bytes(self, key: str) -> bytes:
        return self.path(key).read_bytes()

    def read_head(self, key: str, n: int) -> bytes:
        with self.path(key).open("rb") as f:
            return f.read(n)

    def delete_key(self, key: str) -> None:
        self.writable(key).unlink(missing_ok=True)

    @contextmanager
    def local_copy(self, key: str, work_dir: Path):
        yield self.path(key)   # already on disk; read in place

    def delete_prefix(self, prefix: str) -> int:
        folder = self.writable(prefix)
        if not folder.exists():
            return 0
        count = sum(1 for p in folder.rglob("*") if p.is_file())
        shutil.rmtree(folder)
        return count


class S3Storage:
    backend = "s3"

    def __init__(self, settings: Settings):
        try:
            import boto3
            from botocore.config import Config
        except ImportError as exc:  # pragma: no cover - depends on the optional extra
            raise RuntimeError('S3 storage needs boto3: pip install "pbapi[s3]"') from exc
        if not settings.s3_bucket:
            raise RuntimeError("PB_S3_BUCKET must be set when PB_STORAGE=s3")
        self.settings = settings
        self.bucket = settings.s3_bucket
        config = Config(signature_version="s3v4", s3={"addressing_style": "path"} if settings.s3_endpoint else {})
        # Credentials come from the standard AWS environment variables or the instance role.
        self.client = boto3.client("s3", endpoint_url=settings.s3_endpoint or None, region_name=settings.s3_region, config=config)
        public = settings.s3_public_endpoint or settings.s3_endpoint
        self.signer = boto3.client("s3", endpoint_url=public or None, region_name=settings.s3_region, config=config)

    def upload_target(self, key: str, asset_id: str, content_type: str | None) -> dict:
        params = {"Bucket": self.bucket, "Key": key}
        headers = {}
        if content_type:
            params["ContentType"] = content_type
            headers["Content-Type"] = content_type
        url = self.signer.generate_presigned_url("put_object", Params=params, ExpiresIn=self.settings.url_ttl_seconds)
        return {"method": "PUT", "url": url, "headers": headers}

    def media_url(self, key: str, asset_id: str) -> str:
        return self.signer.generate_presigned_url("get_object", Params={"Bucket": self.bucket, "Key": key},
                                                  ExpiresIn=self.settings.url_ttl_seconds)

    def exists(self, key: str) -> bool:
        from botocore.exceptions import ClientError
        try:
            self.client.head_object(Bucket=self.bucket, Key=key)
            return True
        except ClientError:
            return False

    def size(self, key: str) -> int:
        return int(self.client.head_object(Bucket=self.bucket, Key=key)["ContentLength"])

    def put_file(self, key: str, path: Path) -> None:
        self.client.upload_file(str(path), self.bucket, key)

    def put_bytes(self, key: str, data: bytes) -> None:
        self.client.put_object(Bucket=self.bucket, Key=key, Body=data)

    def read_bytes(self, key: str) -> bytes:
        return self.client.get_object(Bucket=self.bucket, Key=key)["Body"].read()

    def read_head(self, key: str, n: int) -> bytes:
        return self.client.get_object(Bucket=self.bucket, Key=key, Range=f"bytes=0-{n - 1}")["Body"].read()

    def delete_key(self, key: str) -> None:
        self.client.delete_object(Bucket=self.bucket, Key=key)

    @contextmanager
    def local_copy(self, key: str, work_dir: Path):
        work_dir.mkdir(parents=True, exist_ok=True)
        path = work_dir / ("source" + Path(key).suffix)
        self.client.download_file(self.bucket, key, str(path))
        try:
            yield path
        finally:
            path.unlink(missing_ok=True)

    def delete_prefix(self, prefix: str) -> int:
        count = 0
        paginator = self.client.get_paginator("list_objects_v2")
        for page in paginator.paginate(Bucket=self.bucket, Prefix=prefix):
            keys = [{"Key": o["Key"]} for o in page.get("Contents", [])]
            if keys:
                self.client.delete_objects(Bucket=self.bucket, Delete={"Objects": keys})
                count += len(keys)
        return count


def make_storage(settings: Settings) -> Storage:
    if settings.storage_backend == "s3":
        return S3Storage(settings)
    if settings.storage_backend == "local":
        return LocalStorage(settings)
    raise RuntimeError(f"unknown PB_STORAGE '{settings.storage_backend}' (use local or s3)")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(CHUNK), b""):
            digest.update(block)
    return digest.hexdigest()


def read_range(f: BinaryIO, start: int, end: int) -> Iterator[bytes]:
    f.seek(start)
    remaining = end - start + 1
    while remaining > 0:
        block = f.read(min(CHUNK, remaining))
        if not block:
            break
        remaining -= len(block)
        yield block
