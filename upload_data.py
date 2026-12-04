"""Загружает data/train.csv в облачное хранилище (ключ raw/train.csv) через boto3."""
import sys
from pathlib import Path
import storage

src = Path(sys.argv[1] if len(sys.argv) > 1 else "data/train.csv")
if not src.exists():
    sys.exit(f"Файл {src} не найден")

print("Хранилище:", storage.describe())
storage.put_bytes("raw/train.csv", src.read_bytes())
print(f"Загружено: {src} -> raw/train.csv ({src.stat().st_size} байт)")
print("Содержимое хранилища:")
for key, size in storage.list_keys():
    print(f"  {key:<30} {size:>10} байт")
