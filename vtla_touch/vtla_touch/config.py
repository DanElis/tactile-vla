"""Чтение конфига и правки вида a.b=значение из командной строки."""
import copy
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
DEFAULT = ROOT / "configs" / "default.yaml"


def load(path=DEFAULT, overrides=()):
    cfg = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    return override(cfg, overrides)


def override(cfg, items):
    cfg = copy.deepcopy(cfg)
    for item in items:
        key, value = item.split("=", 1)
        *path, last = key.split(".")
        node = cfg
        for p in path:
            node = node[p]
        if last not in node:
            raise KeyError(f"нет такого ключа в конфиге: {key}")
        node[last] = yaml.safe_load(value)
    return cfg


def save(cfg, path):
    Path(path).write_text(yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False), encoding="utf-8")
