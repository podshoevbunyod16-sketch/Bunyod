"""Report package discovery, not unverified Unsloth training capability."""
from __future__ import annotations
from importlib import metadata, util
import os
from pathlib import Path


def python_path(home: Path) -> Path:
    override = os.environ.get('MODELFORGE_UNSLOTH_PYTHON')
    if override:
        return Path(override).expanduser().absolute()
    return home / 'runtimes' / 'unsloth' / ('Scripts/python.exe' if os.name == 'nt' else 'bin/python')


def status() -> dict:
    installed = util.find_spec('unsloth') is not None
    version = None
    if installed:
        try:
            version = metadata.version('unsloth')
        except metadata.PackageNotFoundError:
            pass
    return {'backend':'unsloth', 'package_installed':installed, 'package_version':version,
            'integration_status':'not_implemented', 'hardware_compatibility':'not_checked',
            'training_available':False,
            'message':'Unsloth training is not yet available; package discovery is not a compatibility test.',
            'legacy_hf_status':'The existing experimental PEFT CPU path remains available for compatibility; it is not Unsloth.'}
