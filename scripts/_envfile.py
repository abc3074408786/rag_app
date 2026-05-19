from __future__ import annotations

import re
from pathlib import Path, PurePosixPath


_ENV_LINE_RE = re.compile(r"^\s*([A-Za-z_][A-Za-z0-9_]*)=(.*)$")


def read_env_map(env_file: str | Path) -> dict[str, str]:
    path = Path(env_file)
    if not path.exists():
        raise FileNotFoundError(f"环境文件不存在: {path}")

    values: dict[str, str] = {}
    for raw_line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        match = _ENV_LINE_RE.match(raw_line)
        if not match:
            continue
        key = match.group(1)
        value = match.group(2).strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
            value = value[1:-1]
        values[key] = value
    return values


def update_env_file(env_file: str | Path, updates: dict[str, str]) -> list[tuple[str, str | None, str]]:
    path = Path(env_file)
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    line_by_key: dict[str, int] = {}
    old_values = read_env_map(path)

    for idx, raw_line in enumerate(lines):
        match = _ENV_LINE_RE.match(raw_line)
        if match:
            line_by_key[match.group(1)] = idx

    changes: list[tuple[str, str | None, str]] = []
    for key, new_value in updates.items():
        old_value = old_values.get(key)
        changes.append((key, old_value, new_value))
        rendered = f"{key}={new_value}"
        if key in line_by_key:
            lines[line_by_key[key]] = rendered
        else:
            lines.append(rendered)

    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return changes


def resolve_host_path(env_file: str | Path, raw_path: str, *, default: str) -> Path:
    base_dir = Path(env_file).resolve().parent
    value = raw_path.strip() if raw_path else default
    path = Path(value)
    if not path.is_absolute():
        path = (base_dir / path).resolve()
    else:
        path = path.resolve()
    return path


def map_container_path_to_host(
    container_path: str,
    *,
    host_mount_path: Path,
    container_mount_path: str,
) -> Path:
    container_mount = PurePosixPath(container_mount_path)
    target = PurePosixPath(container_path)
    try:
        relative = target.relative_to(container_mount)
    except ValueError as exc:
        raise ValueError(
            f"容器路径 {container_path!r} 不在挂载根 {container_mount_path!r} 下"
        ) from exc
    return (host_mount_path / Path(*relative.parts)).resolve()


def map_host_path_to_container(
    host_path: Path,
    *,
    host_mount_path: Path,
    container_mount_path: str,
) -> str:
    resolved_host = host_path.resolve()
    resolved_mount = host_mount_path.resolve()
    try:
        relative = resolved_host.relative_to(resolved_mount)
    except ValueError as exc:
        raise ValueError(
            f"宿主机路径 {str(resolved_host)!r} 不在挂载目录 {str(resolved_mount)!r} 下，容器内不可见"
        ) from exc

    container_path = PurePosixPath(container_mount_path)
    for part in relative.parts:
        container_path /= part
    return container_path.as_posix()


def derive_served_model_name(model_dir_name: str) -> str:
    name = model_dir_name.strip()
    if not name:
        raise ValueError("模型目录名不能为空")
    if name.endswith("-merged"):
        name = name[: -len("-merged")]
    return name.replace("___", ".")
