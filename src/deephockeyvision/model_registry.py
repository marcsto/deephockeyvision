"""The released models: names, versions, files and digests.

One table says which files production inference needs, what each is called in
the release (DeepHockeyVision-*), its version, and the exact
bytes (sha256). Every loader finds its files through ``models_dir()``:
``DEEPHOCKEYVISION_MODELS`` when set, else a source checkout's
``data/production_models`` when present, else ``<data_root>/models``
(``~/DeepHockeyVision/models`` by default).

Versions: major = a new method generation or an
incompatible output; minor = new weights or output-changing improvements;
patch = no change in outputs. A version is a name; the sha256 is the identity.
Text files (JSON) are hashed with Unix line endings, so a Windows checkout
verifies the same as a Linux one.

``python -m deephockeyvision.model_registry`` lists the release;
``--verify`` checks every file against its digest; ``--download`` fetches
missing or altered release files from a configured release base URL and
verifies every digest before moving them into place.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

from deephockeyvision import settings

MODELS_DIR_ENV = "DEEPHOCKEYVISION_MODELS"
MODELS_BASE_URL_ENV = "DEEPHOCKEYVISION_MODELS_URL"
# Default GitHub Release base URL for stripped public model assets; override via
# --base-url or DEEPHOCKEYVISION_MODELS_URL for local staging or mirrors.
DEFAULT_RELEASE_BASE_URL: str | None = (
    "https://github.com/marcsto/deephockeyvision/releases/download/models-v1.0.0"
)
_REPO_MODELS = Path(__file__).resolve().parents[2] / "data" / "production_models"
_TEXT_SUFFIXES = (".json",)


def models_dir(environ=os.environ) -> Path:
    """Where the model files live (see the module docstring)."""
    value = environ.get(MODELS_DIR_ENV)
    if value:
        return Path(value)
    if _REPO_MODELS.is_dir():
        return _REPO_MODELS
    return Path(settings.get("data_root", environ)) / "models"


def path(relative: str) -> Path:
    """The file ``relative`` (as listed in the registry) under ``models_dir()``."""
    return models_dir() / relative


def release_asset_name(relative: str) -> str:
    """Flat, URL-safe attachment filename for a registry-relative model file."""
    return relative.replace("\\", "/").replace("/", "--")


@dataclass(frozen=True)
class ReleasedModel:
    name: str
    version: str
    internal: str  # the training run / generation name used inside the project
    role: str
    files: dict[str, str] = field(default_factory=dict)  # relative path -> sha256


RELEASED: tuple[ReleasedModel, ...] = (
    ReleasedModel(
        "DeepHockeyVision-Camera", "1.1.0", "hrnet_w18_v3_multiseason",
        "rink-line segmentation and camera-pose head for the camera solve (multi-season 32-arena student)",
        {"rink/hrnet_w18_v3_multiseason.pt":
            "bfb6a1cc47f72c66092ff667a5c597193d294cb985550d502509cb46ade43b7f"}),
    ReleasedModel(
        "DeepHockeyVision-Players", "1.0.0", "convnext_tiny_v6_frozen",
        "player identity from crops; the numbers each player wore in training ride along",
        {"identity/convnext_tiny_v6_frozen/best.pt":
            "cb8a954deddba272ae8a764b778ec93a2b290935648036872d7c4bb9cf089cc9",
         "identity/convnext_tiny_v6_frozen/player_numbers.json":
            "b6e9f43d3cc140802267473754ac323badb16423b7f1eb78c64cd6e84d2e7d2a"}),
    ReleasedModel(
        "DeepHockeyVision-Numbers", "1.1.0", "number_reader_v2",
        "sweater-number reader (3-season training with jersey-color invariance)",
        {"identity/number_reader_v2/best.pt":
            "28b99153d8e0003197a12ffe4a2b39338ce32808bdab78f105489fade302b1db"}),
    ReleasedModel(
        "DeepHockeyVision-HomeAwayRef", "1.0.0", "npclf_v1",
        "dark jersey / light jersey / official / not on the ice, per crop",
        {"identity/npclf_v1.pt":
            "baf09bf2f6ed0486b6e718e635289cdaf1a29686fdc5be672a811cf6e7154a8a"}),
    ReleasedModel(
        "DeepHockeyVision-GroundPoint", "1.1.0", "playerxy_v003",
        "the image point on the ice under a player's shoulders (3D pinhole geometry scalars)",
        {"playerxy/v003.pt":
            "3fe373c9d2f313081ecdc5603850be7289c443e0c8df415ca86b5acbbb6b91b9"}),
    ReleasedModel(
        "DeepHockeyVision-Puck", "1.0.0", "puck_net_v012",
        "puck detector (calibrated scores)",
        {"puck/puck_net_v012.pt":
            "fdd054338cf1e02ee3b4db21bc87d2f12f1a6444d10fdeff43d5e566f471498a"}),
    ReleasedModel(
        "DeepHockeyVision-PuckScene", "1.0.0", "occlusion_prior_v2b",
        "where a hidden puck likely is, from the whole scene",
        {"puck/occlusion_prior_v2b.pt":
            "4bcc5b4e9a043fb6ba3d919505a04ea7d02aaa2fc968e91c4bedb46380eb4b13"}),
    ReleasedModel(
        "DeepHockeyVision-Analytics", "1.0.0", "gapfill_v001+v002, entry_typing_v002, prior_selector_v1",
        "small tree models: possession gap-fillers, zone-entry typing, the inferred-puck selector",
        {"possession/gapfill_v001.npz":
            "0d094b9211bee116cb438086c432f8ad5b123492b9e089c04159c40a51812ca4",
         "possession/gapfill_v001.json":
            "2a218c39165b848527e9162898c4e942989b45fb31090420f87d2e279fadad36",
         "possession/gapfill_v002.npz":
            "95cc94f3b0c7e421371438ff44822c204d765676a1e0228b867265cbc18264d6",
         "possession/gapfill_v002.json":
            "439a6eb3e9770b44b8cd414f46998eb4fc6f6867df8493ebce100d1bc4a67558",
         "entries/entry_typing_v002.npz":
            "f366d656c2f02d353b85badf9dbd83b06c036008f7aa4b33a23f9f3a603d83f7",
         "entries/entry_typing_v002.json":
            "1751a9bd9b9c571e29871d9b9325a00ed957164466698e5e7b23b373f69840eb",
         "puck/prior_selector_v1.npz":
            "d8c8794eb98278dde6e0a715b1ef6c6ca2c1360d2986330e3477e052e2cf96c2",
         "puck/prior_selector_v1.manifest.json":
            "297b3e44ac89e23481ede09c282e9b589dc3fcaeddda74d1cf92269ecbe84037"}),
    ReleasedModel(
        "DeepHockeyVision-EntityPuck", "7.4.0", "entity_puck_p6_v001+traj3d_v001+ctrl_to_v001+pre_shot_v001+all_pass_v002+to_refiner_v001+hockey_dinov2s_motion_v1+entity_puck_p1_v001",
        "space-time entity transformer with 5-channel micro-temporal hockey-fine-tuned DINOv2-S, "
        "multi-scale 2D+Time SpaceTimeGridHead (34x80), bi-directional GridToEntityFeedback, "
        "uniform-30 Hz PuckTrajNet3D monocular 3D airborne and continuous trajectory refiner "
        "(Pre-Lift + tiled 30 Hz ray-height and selective silent recovery), detached multi-scale "
        "temporal ControlTurnoverHead with TO-guided probability-mass possession decoding, detached "
        "shot-anchored causal PreShotPassRefiner, detached 30 Hz physics & control AllPassRefiner, "
        "detached TurnoverRefiner, closed-loop Pass-2 refinement, and unified 2D posterior (visual 2-seed default + "
        "kinematics-only fallback)",
        {"puck_entity/hockey_dinov2s_motion_merged.pt":
            "691f636908d5a7056c445d8824b2fbd7274e7a195b7b396dfc663e8da9a29de2",
         "puck_entity/entity_puck_p6_v001_s1.pt":
            "c431b6bfc35060f6f2d9f6fc47cc530531263fe539782220575f09b3c9c906e0",
         "puck_entity/entity_puck_p6_v001_s2.pt":
            "5208da2883844b119f24ca6aca42ce44e5b25dc816283c8da10ac2cf96962b32",
         "puck_entity/traj3d_v001_s1.pt":
            "baf36e1a56a7f09058516be8ba390a3650f965dd315cc2e281b4ff3f9b6a95bd",
         "puck_entity/traj3d_v001_s2.pt":
            "dd1871f5571123ea9e4abaa4741a415d7627e69054195dddf9b04fe3ea98e954",
         "puck_entity/ctrl_to_v001_s1.pt":
            "cc3f65e8b73c9eeea33486634a9b92a39fa81b1390c9872c85dba665cabe0721",
         "puck_entity/ctrl_to_v001_s2.pt":
            "9a77f6b5b333cbfb2722daea56a3f235929d33a3cb465a3d77903aa6bdc3a09b",
         "puck_entity/pre_shot_v001_s1.pt":
            "0932f2b020e86ecf4706669cbc6cea51d0c41a46bbbe2f2d38bb80700d6498c7",
         "puck_entity/pre_shot_v001_s2.pt":
            "d2f6368111e3e9ffae41a913fcc80cc48dc757972d46feb18424d33707774c86",
         "puck_entity/all_pass_v002_s1.pt":
            "fe1a5acb9bf7ba790d73dc8e9aa9f24a5a12ff98a14a56bfa7b8da7a9f42b8c7",
         "puck_entity/all_pass_v002_s2.pt":
            "c7e0f2881d037975cbfb4fe428305e2bc6965ba547579fff45b345256151e21d",
         "puck_entity/to_refiner_v001_s1.pt":
            "1cc81a323513f385988eb409766a735a8b1d1d0f4b1c1b17c493b84c6ebe4d6a",
         "puck_entity/to_refiner_v001_s2.pt":
            "0250fa5a12e40f3ffec3aecbb1d922a49cb1bb0942c082e00a999dd2c5b6704a",
         "puck_entity/entity_puck_p7_v001.provenance.json":
            "858ffe86675f3448d2d397775ee9b4ed09c77c263ca0a94e33fc19db1d491348",
         "puck_entity/entity_puck_p1_v001_s1.pt":
            "d7e421fb2873c59b51f8933c2a2b75b8e5b539f39e0b122f2acee452f449b60f",
         "puck_entity/entity_puck_p1_v001_s2.pt":
            "5644d942dbc14b888288e4dcecdf45a4db920d80fb2f869b20b8d819a2437114",
         "puck_entity/entity_puck_p1_v001.provenance.json":
            "e9b5764117ba7d1e569b16621ace754e5955287949dad95badfe9663c9495397"}),
)

# Used as published by their authors; downloaded on first use, not redistributed.
THIRD_PARTY: tuple[dict, ...] = (
    {"name": "RT-DETRv2-R50", "role": "person detector", "source": "huggingface",
     "repo": "PekingU/rtdetr_v2_r50vd", "revision": "282494075698cab9faa1096ae26856890030c817"},
    {"name": "DINOv2-Small-Reg4", "role": "player crop visual encoder (EntityPuck Phase 2)",
     "source": "timm/huggingface", "repo": "timm/vit_small_patch14_reg4_dinov2.lvd142m"},
    {"name": "PP-OCRv5_server_det + en_PP-OCRv5_mobile_rec", "role": "broadcast clock OCR",
     "source": "paddleocr 3.3.2"},
)


TURNOVER_VERSION = "to_refiner_v001"
TURNOVER_FILES = tuple(f"puck_entity/{TURNOVER_VERSION}_s{i}.pt" for i in (1, 2))


def turnover_sha256(root: Path | None = None) -> str:
    base = Path(root) if root is not None else models_dir()
    raw = hashlib.sha256(b"".join((base / rel).read_bytes() for rel in TURNOVER_FILES)).hexdigest()
    return str(original_sha256(raw))


def file_sha256(file: str | Path) -> str:
    """sha256 of a model file; text files with Unix line endings."""
    file = Path(file)
    data = file.read_bytes()
    if file.suffix in _TEXT_SUFFIXES:
        data = data.replace(b"\r\n", b"\n")
    return hashlib.sha256(data).hexdigest()


def by_file(relative: str) -> ReleasedModel | None:
    """The released model a file belongs to (``relative`` as in the registry)."""
    rel = relative.replace("\\", "/")
    return next((m for m in RELEASED if rel in m.files), None)


def relative_name(any_path: str | Path) -> str | None:
    """A model path (absolute, from any machine) as its registry-relative name."""
    parts = str(any_path).replace("\\", "/").split("/")
    if "production_models" in parts:
        return "/".join(parts[parts.index("production_models") + 1:])
    try:
        return Path(any_path).resolve().relative_to(models_dir().resolve()).as_posix()
    except ValueError:
        return None


# sha256 of the inference-only copies a public install downloads
# (``release.export_models --out``: training records stripped, same weights;
# deterministic). Regenerate when a released file changes. The camera's
# per-arena calibration is release-only: ``rink.arena_centers`` reads it from
# the models folder when present, else from a development checkout's data.
RELEASE_COPIES: dict[str, str] = {
    "rink/hrnet_w18_v3_multiseason.pt":
        "5ce58a0f3f26e3f59437840df3904b329847d3afe9c8d6d9517b4a1e2487ff88",
    "identity/convnext_tiny_v6_frozen/best.pt":
        "b7fec1fa6a59db1ab2b1a0e448d5e23674a3571eb86b30854ba511f13d8b748d",
    "identity/convnext_tiny_v6_frozen/player_numbers.json":
        "0afa4f06c124bc2fd5e58963d4cbf78c850ef7f9c91235d29b6f5797ced65c21",
    "identity/number_reader_v2/best.pt":
        "7e796fd4210ae01ae3feacca7c129807819b08dbc5531e76cd24c244fdf65d70",
    "identity/npclf_v1.pt":
        "b1e96a552a73d1c64de7adbedb8b82d6039c71eb590aeb1add814a621d62daf9",
    "playerxy/v003.pt":
        "2dcf0eba86bba5b4b10e54565212774843aebff4e8360e28bd66d865b9a0d7f7",
    "puck/puck_net_v012.pt":
        "c3d4247b2d9fbefe35b22420fe94471c466737530b98e63ba03bf1283ad6e8f3",
    "puck/occlusion_prior_v2b.pt":
        "b85fdaa37f180e0d6486f4f0e418fdc3469b9d5a6b9e59967821c1bac668ea33",
    "possession/gapfill_v001.npz":
        "0d094b9211bee116cb438086c432f8ad5b123492b9e089c04159c40a51812ca4",
    "possession/gapfill_v001.json":
        "07e4268e9d714980a721d835edd9af0e31e7ce2880816519259851a432f4c50b",
    "possession/gapfill_v002.npz":
        "95cc94f3b0c7e421371438ff44822c204d765676a1e0228b867265cbc18264d6",
    "possession/gapfill_v002.json":
        "eb77786014d93b7b8d7b4f2a4f7ec890e261f7730a4c4f713944b942f46b9a54",
    "entries/entry_typing_v002.npz":
        "f366d656c2f02d353b85badf9dbd83b06c036008f7aa4b33a23f9f3a603d83f7",
    "entries/entry_typing_v002.json":
        "fb66adb24f57de6b9d90fadc75e76e667ad0af43987305463b7873b7c171b364",
    "puck/prior_selector_v1.npz":
        "d8c8794eb98278dde6e0a715b1ef6c6ca2c1360d2986330e3477e052e2cf96c2",
    "puck/prior_selector_v1.manifest.json":
        "297b3e44ac89e23481ede09c282e9b589dc3fcaeddda74d1cf92269ecbe84037",
    "puck_entity/hockey_dinov2s_motion_merged.pt":
        "691f636908d5a7056c445d8824b2fbd7274e7a195b7b396dfc663e8da9a29de2",
    "puck_entity/entity_puck_p6_v001_s1.pt":
        "c431b6bfc35060f6f2d9f6fc47cc530531263fe539782220575f09b3c9c906e0",
    "puck_entity/entity_puck_p6_v001_s2.pt":
        "5208da2883844b119f24ca6aca42ce44e5b25dc816283c8da10ac2cf96962b32",
    "puck_entity/traj3d_v001_s1.pt":
        "baf36e1a56a7f09058516be8ba390a3650f965dd315cc2e281b4ff3f9b6a95bd",
    "puck_entity/traj3d_v001_s2.pt":
        "dd1871f5571123ea9e4abaa4741a415d7627e69054195dddf9b04fe3ea98e954",
    "puck_entity/ctrl_to_v001_s1.pt":
        "cc3f65e8b73c9eeea33486634a9b92a39fa81b1390c9872c85dba665cabe0721",
    "puck_entity/ctrl_to_v001_s2.pt":
        "9a77f6b5b333cbfb2722daea56a3f235929d33a3cb465a3d77903aa6bdc3a09b",
    "puck_entity/pre_shot_v001_s1.pt":
        "d9b38ea5a7b3b554e0e1189fdb75e233fa63c0511a6ae2b7544509f529e98ca4",
    "puck_entity/pre_shot_v001_s2.pt":
        "43d5204e69e4e636b53b66d6c68f6a583e120be18211ac5bc7c127eefbd6ed72",
    "puck_entity/all_pass_v002_s1.pt":
        "906ac20a7f2f409a1e1743453d4371233cf340554757e842add6ff04cf91ea8a",
    "puck_entity/all_pass_v002_s2.pt":
        "8efa8a8c54609edc51d377840b9ee5f9ab6903020b7ee7be701e72c75bddb9f3",
    "puck_entity/to_refiner_v001_s1.pt":
        "af4eda4a4cc7b1ca1bf04986a31927ec12d4ebcdfeb05b4def3129f8db26892c",
    "puck_entity/to_refiner_v001_s2.pt":
        "64282e75fbd87e77d32dc994a9a6ef5a7f8e799f8129894b32547fab166708da",
    "puck_entity/entity_puck_p7_v001.provenance.json":
        "858ffe86675f3448d2d397775ee9b4ed09c77c263ca0a94e33fc19db1d491348",
    "puck_entity/entity_puck_p1_v001_s1.pt":
        "d7e421fb2873c59b51f8933c2a2b75b8e5b539f39e0b122f2acee452f449b60f",
    "puck_entity/entity_puck_p1_v001_s2.pt":
        "5644d942dbc14b888288e4dcecdf45a4db920d80fb2f869b20b8d819a2437114",
    "puck_entity/entity_puck_p1_v001.provenance.json":
        "e9b5764117ba7d1e569b16621ace754e5955287949dad95badfe9663c9495397",
    "rink/arena_centers/arena_centers_2024-2025.json":
        "2a39d76f58297e15982261625736f79dabed1767c555ef5ebc475e1a1f5b5523",
    "rink/arena_centers/arena_centers_2025-2026.json":
        "a37c0931fb4e9406ee404fb260a279ccf118a2e75111b26ed26746946e9a3ecd",
}


# Combined ensemble digests of stripped release copies -> canonical original digests.
COMBINED_RELEASE_COPIES: dict[str, str] = {
    "672a961ab7e6738c28571ba96ad512ab9a941fcef38015974463669156b4c429":
        "ba12f4ed5ba65ea36aa2fb665d2d411ee43433cf057354b6560687685b851cc7",  # rink/hrnet_w18_yellowline_v2_solverpose.pt (camera 1.0.0/1.1.0)
    "fe0dc8e727fa255a7a17f2d8075b63d9f9bb8241b2cfc3601671a612358eb297":
        "cea21059a0bf9782dae0141ee68ce857ce499b0983fe554e4a03c315642671fa",  # playerxy/v002.pt (camera 1.0.0)
    "ab5a7b6d50a6f48c91c3727a8c7a75ce10fc7fb4a60637f01aff94fc14b4ca57":
        "7172b39f4843d191162e1586d5b26c5b3e56ade939ccbf7caf23ae2e6d77ffce",  # pre_shot_v001
    "ab1906df1c7ea4dcadeda25fb095159eacc9e48efc30249e0d3babaaed7222ff":
        "4807fa9c7598957ac75063bce61c1362137a037d03d18499f3fcbc909c93b48a",  # all_pass_v002
    "59523898e9c6d0c97f8cf833a38a49165f199a8579a76a096fdbfdc61e6b7dff":
        "6e39d2db5ae98ec450af1db4cf9436bc4f353f8efefaf4e5c93a5725a2820e4d",  # to_refiner_v001
}

# A release copy stands for the file it was made from. Digests stamped into
# outputs (and every check on them) use the original's, so a run on the
# release models records the same model identities as one on the originals.
_ORIGINAL_OF: dict[str, str] = {
    **{RELEASE_COPIES[rel]: sha for m in RELEASED for rel, sha in m.files.items() if rel in RELEASE_COPIES},
    **COMBINED_RELEASE_COPIES,
}


def original_sha256(sha256: str | None) -> str | None:
    """The released file a digest stands for: a release copy's digest maps to
    its original's; any other digest is returned unchanged."""
    return _ORIGINAL_OF.get(sha256, sha256)


def verify(models: tuple[ReleasedModel, ...] = RELEASED, *, root: Path | None = None) -> list[str]:
    """Every missing or altered file; empty when the release is intact."""
    base = Path(root) if root is not None else models_dir()
    problems = []
    for model in models:
        for rel, sha in model.files.items():
            file = base / rel
            if not file.is_file():
                problems.append(f"{model.name}: missing {rel}")
            elif file_sha256(file) not in (sha, RELEASE_COPIES.get(rel)):
                problems.append(f"{model.name}: {rel} differs from {model.version}")
    listed = {rel for m in models for rel in m.files}
    for rel, sha in RELEASE_COPIES.items():  # release-only files, checked where present
        if rel not in listed and (base / rel).is_file() and file_sha256(base / rel) != sha:
            problems.append(f"{rel} differs from the release")
    return problems


def resolve_release_base_url(base_url: str | None = None, environ=os.environ) -> str | None:
    """Base URL for downloading released model assets, or None if not configured."""
    value = base_url if base_url is not None else environ.get(MODELS_BASE_URL_ENV) or DEFAULT_RELEASE_BASE_URL
    if not value or not str(value).strip():
        return None
    return str(value).strip().rstrip("/")


def _expected_digests(models: tuple[ReleasedModel, ...] = RELEASED, *,
                      include_release_only: bool = True) -> list[tuple[str, tuple[str, ...]]]:
    entries: list[tuple[str, tuple[str, ...]]] = []
    listed: set[str] = set()
    for model in models:
        for rel, sha in model.files.items():
            listed.add(rel)
            allowed = (sha, RELEASE_COPIES[rel]) if rel in RELEASE_COPIES and RELEASE_COPIES[rel] != sha else (sha,)
            entries.append((rel, allowed))
    if include_release_only:
        for rel, sha in RELEASE_COPIES.items():
            if rel not in listed:
                entries.append((rel, (sha,)))
    return entries


def _download_one(url: str, target: Path, allowed_digests: tuple[str, ...], *, timeout: float) -> str:
    import requests

    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{target.name}.tmp-", suffix=target.suffix, dir=target.parent)
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        with requests.get(url, stream=True, timeout=timeout) as resp:
            resp.raise_for_status()
            with tmp_path.open("wb") as fh:
                for chunk in resp.iter_content(chunk_size=1 << 20):
                    if chunk:
                        fh.write(chunk)
        got = file_sha256(tmp_path)
        if got not in allowed_digests:
            raise ValueError(
                f"digest mismatch for {target.name}: got {got}, expected one of {list(allowed_digests)}"
            )
        os.replace(tmp_path, target)
        return got
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def download(
    dest: Path | str | None = None,
    *,
    base_url: str | None = None,
    models: tuple[ReleasedModel, ...] = RELEASED,
    include_release_only: bool | None = None,
    force: bool = False,
    timeout: float = 120.0,
) -> list[Path]:
    """Download missing or altered release model files and verify every SHA-256."""
    resolved_base = resolve_release_base_url(base_url)
    if not resolved_base:
        raise RuntimeError(
            f"No model release base URL is configured yet. Pass --base-url, set {MODELS_BASE_URL_ENV}, "
            f"or point {MODELS_DIR_ENV} at an existing models folder."
        )
    if include_release_only is None:
        include_release_only = models is RELEASED
    target_root = Path(dest) if dest is not None else models_dir()
    downloaded: list[Path] = []
    for rel, allowed in _expected_digests(models, include_release_only=include_release_only):
        target = target_root / rel
        if not force and target.is_file() and file_sha256(target) in allowed:
            continue
        url = f"{resolved_base}/{release_asset_name(rel)}"
        _download_one(url, target, allowed, timeout=timeout)
        downloaded.append(target)
    return downloaded


def ensure_models(
    models: tuple[ReleasedModel, ...] = RELEASED,
    *,
    root: Path | None = None,
    auto_download: bool = False,
    base_url: str | None = None,
    include_release_only: bool | None = None,
    timeout: float = 120.0,
) -> list[str]:
    """Verify models, optionally downloading missing files when a release URL is available."""
    target_root = Path(root) if root is not None else models_dir()
    problems = verify(models, root=target_root)
    if problems and auto_download and resolve_release_base_url(base_url):
        download(target_root, base_url=base_url, models=models,
                 include_release_only=include_release_only, timeout=timeout)
        problems = verify(models, root=target_root)
    return problems


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="The released DeepHockeyVision models.")
    ap.add_argument("--verify", action="store_true", help="check every file against its sha256")
    ap.add_argument("--download", action="store_true", help="download missing or altered release files")
    ap.add_argument("--dest", type=Path, default=None, help="destination folder for --download (default: models_dir)")
    ap.add_argument("--base-url", default=None,
                    help=f"base URL hosting release assets (default: {MODELS_BASE_URL_ENV})")
    ap.add_argument("--force", action="store_true", help="re-download even files that already verify")
    args = ap.parse_args(argv)
    target_dir = args.dest.resolve() if args.dest else models_dir()
    print(f"models folder: {target_dir}")
    for m in RELEASED:
        print(f"  {m.name} {m.version}  ({m.internal}): {m.role}")
        for rel in m.files:
            print(f"      {rel}")
    for t in THIRD_PARTY:
        print(f"  {t['name']} (third party, {t['source']}): {t['role']}")
    if args.download:
        try:
            fetched = download(target_dir, base_url=args.base_url, force=args.force)
        except Exception as exc:  # noqa: BLE001
            print(f"FAIL download: {exc}")
            return 1
        print(f"download: fetched {len(fetched)} file(s)")
    if args.verify or args.download:
        problems = verify(root=target_dir)
        for problem in problems:
            print(f"FAIL {problem}")
        print("verify:", "PASS" if not problems else f"{len(problems)} problem(s)")
        return 1 if problems else 0
    return 0


if __name__ == "__main__":
    sys.exit(main())
