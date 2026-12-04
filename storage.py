"""Работа с объектным хранилищем (S3-совместимое: Backblaze B2, Cloudflare R2, AWS S3 ...).

Если переменная S3_BUCKET НЕ задана, включается ЛОКАЛЬНЫЙ режим (папка local_bucket/) —
только для отладки на маленькой выборке. Для сдачи лабораторной всё должно идти через облако.
"""
import os
from pathlib import Path

LOCAL_DIR = Path("local_bucket")


def is_cloud() -> bool:
    return bool(os.environ.get("S3_BUCKET"))


def describe() -> str:
    return f"S3 бакет «{os.environ['S3_BUCKET']}» ({os.environ.get('S3_ENDPOINT')})" if is_cloud() \
        else f"ЛОКАЛЬНАЯ папка {LOCAL_DIR}/ (НЕ облако!)"


def _client():
    import boto3
    from botocore.config import Config

    return boto3.client(
        "s3",
        endpoint_url=os.environ["S3_ENDPOINT"],
        aws_access_key_id=os.environ["S3_KEY_ID"].strip(),
        aws_secret_access_key=os.environ["S3_SECRET"].strip(),
        region_name=os.environ.get("S3_REGION") or None,
        config=Config(
            signature_version="s3v4",
            # новые версии boto3 по умолчанию добавляют контрольные суммы, которые B2 может не принимать
            request_checksum_calculation="when_required",
            response_checksum_validation="when_required",
        ),
    )


def put_bytes(key: str, data: bytes) -> None:
    if is_cloud():
        _client().put_object(Bucket=os.environ["S3_BUCKET"], Key=key, Body=data)
    else:
        path = LOCAL_DIR / key
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)


def get_bytes(key: str) -> bytes:
    if is_cloud():
        return _client().get_object(Bucket=os.environ["S3_BUCKET"], Key=key)["Body"].read()
    return (LOCAL_DIR / key).read_bytes()


def list_keys(prefix: str = "") -> list[tuple[str, int]]:
    if is_cloud():
        resp = _client().list_objects_v2(Bucket=os.environ["S3_BUCKET"], Prefix=prefix)
        return [(o["Key"], o["Size"]) for o in resp.get("Contents", [])]
    return [(str(p.relative_to(LOCAL_DIR)), p.stat().st_size)
            for p in LOCAL_DIR.rglob("*") if p.is_file() and str(p.relative_to(LOCAL_DIR)).startswith(prefix)]
