"""Training, model and serving (Azure image and Docker image) must pin the same library
versions, or the endpoint could load the model with a different scikit-learn than it was
trained with."""

import re
from pathlib import Path

import pytest

from aiops.pyfunc import PIP_REQUIREMENTS

ROOT = Path(__file__).resolve().parents[2]
SOURCES = [
    "environments/conda.yml",
    "endpoints/env/conda-serve.yml",
    "docker/requirements.txt",
    "tests/requirements-serve.txt",
    "requirements-ci.txt",
]
PIN = re.compile(r"^[\s-]*([A-Za-z0-9_.-]+)(?:\[[^\]]*\])?==(\S+)", re.MULTILINE)


def _pins(text: str) -> dict[str, str]:
    return {name.lower(): version for name, version in PIN.findall(text)}


def test_pins_agree_everywhere():
    pins = {src: _pins((ROOT / src).read_text()) for src in SOURCES}
    pins["aiops.pyfunc.PIP_REQUIREMENTS"] = _pins("\n".join(PIP_REQUIREMENTS))
    seen: dict[str, tuple[str, str]] = {}
    clashes = []
    for src, found in pins.items():
        for name, version in found.items():
            if name in seen and seen[name][1] != version:
                clashes.append(f"{name}: {seen[name][0]}={seen[name][1]} vs {src}={version}")
            seen.setdefault(name, (src, version))
    assert not clashes, clashes


@pytest.mark.parametrize("image", ["endpoints/env/conda-serve.yml", "docker/requirements.txt"])
def test_serving_image_has_every_model_requirement(image):
    serve = _pins((ROOT / image).read_text())
    assert _pins("\n".join(PIP_REQUIREMENTS)).items() <= serve.items()
