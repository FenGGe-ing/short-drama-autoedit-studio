"""Metadata-only local model preflight for new bundled editing jobs."""
from pathlib import Path
from stat import S_ISREG


_FILES = (("server", "服务程序"), ("model", "主模型文件"), ("projection", "视觉投影文件（mmproj）"))


def _require_file(path, label):
    try:
        info = path.stat()
    except OSError:
        info = None
    if info is None or not S_ISREG(info.st_mode) or not info.st_size:
        raise ValueError(f"内置模型的{label}缺失、为空或不可访问。\n{path}")


def _load(component):
    # Use the worker's own profile selection, path resolution and argument allowlist.
    # Import lazily so loading the UI never reads a model profile or starts a worker.
    from edit_job import BUNDLED_MODEL_PROFILE, ROOT, bundled_model_profile

    component = Path(component)
    profile = bundled_model_profile(component)
    if profile is None:
        # A source checkout may legitimately have no bundled model. A portable
        # installation (including a partial copy) must keep its model profile.
        config = Path("autoedit") / BUNDLED_MODEL_PROFILE
        for root in dict.fromkeys((component, ROOT)):
            if ((root / config.parent).exists() or (root / "主要文件校验.json").is_file()
                    or (root / "完整文件校验.json").is_file() or (root / "自动剪辑.exe").is_file()):
                raise ValueError(f"内置模型缺少配置文件。\n{root / config}")
        return None

    from . import model_policy

    for field, label in _FILES:
        _require_file(Path(profile[field]), label)
    # Argument paths are relative to the server's working directory. The
    # top-level model, projector and executable were relative to profile.json.
    try:
        arguments = list(model_policy.argument_files(profile))
    except ValueError as exc:
        raise ValueError("内置模型配置缺少有效的文件路径，请检查 --ple 等参数。") from exc
    for option, path in arguments:
        _require_file(path, "第二分片（--ple）" if option == "--ple" else f"参数文件（{option}）")
    if Path(profile["model"]).name == model_policy._MODEL and not any(key == "--ple" for key, _ in arguments):
        raise ValueError("内置模型配置未指定第二分片（--ple）。")
    if model_policy.bundled_local({"model_profile": profile}):
        _require_file(Path(profile["server"]).with_name("llama-server-impl.dll"), "服务运行库")
    return profile


def checked_bundled_profile(component: Path):
    """Return the same profile used by the worker, checking only explicitly needed files."""
    try:
        return _load(component)
    except (OSError, RuntimeError, ValueError) as exc:
        detail = str(exc)
        if detail.startswith("实验模型"):
            detail = detail.replace("实验模型", "内置模型", 1)
            for field, label in _FILES:
                detail = detail.replace(f"可读的 {field} 文件", f"可读的{label}", 1)
        if not detail.startswith("内置模型"):
            detail = "内置模型配置 profile.json 或模型文件参数无效。"
        raise ValueError(detail + "\n请检查完整免安装包中的 autoedit/qwen4 目录。") from exc


def bundled_error(component: Path) -> str:
    """Return a displayable error without creating output directories or loading weights."""
    try:
        checked_bundled_profile(component)
    except ValueError as exc:
        return str(exc)
    return ""
