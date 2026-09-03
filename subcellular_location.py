"""Subcellular-location annotations and location-aware token embeddings.

The location vocabulary is intentionally separate from the gene and protein
vocabularies.  A feature may have more than one location; their learned
embeddings are averaged and added to the original token embedding.  Features
without an annotation receive an exact zero vector.

Accepted annotation formats
---------------------------
Long-form TSV/CSV files use these columns::

    feature_type    feature_id    subcellular_location
    gene            LMNA          nucleus
    gene            CD74          endoplasmic reticulum
    gene            CD74          plasma membrane
    protein         CD74          plasma membrane

JSON files may use ``{"gene": {"LMNA": ["nucleus"]}, "protein": ...}``.
For a single modality, a plain ``{"LMNA": ["nucleus"]}`` mapping is also
accepted.  Location labels are stripped, whitespace-normalized, and
case-folded.  Feature identifiers are matched exactly first, followed by an
unambiguous whitespace-trimmed, case-insensitive match.  Model special tokens
never receive location annotations.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import re
import warnings
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any, List, Mapping, Optional, Sequence, Tuple, Union

import torch
from torch import Tensor, nn
from torch.nn import functional as F


SCHEMA_VERSION = 2
LOCATION_CHECKPOINT_VERSION = 2
NO_LOCATION = "<no_location>"
VALID_FEATURE_TYPES = frozenset({"gene", "protein", "all"})
_MISSING_LOCATIONS = frozenset(
    {
        "",
        "-",
        "<na>",
        "na",
        "n/a",
        "nan",
        "none",
        "not annotated",
        "not available",
        "not detected",
        "null",
        "unannotated",
        "unknown",
    }
)
_SPECIAL_TOKEN_MATCH_KEYS = frozenset({"cls", "<cls>", "<pad>", "<eoc>"})
LOCATION_ARTIFACT_FILENAMES = (
    "subcellular_locations.tsv",
    "subcellular_location_manifest.json",
)
_LOCATION_SPLIT = re.compile(r"[;|]")
_WHITESPACE = re.compile(r"\s+")

_LOCATION_STATE_NAMES = frozenset(
    {
        "location_embedding.weight",
        "token_location_ids",
        "fusion_scale",
        "max_locations_per_token",
        "location_checkpoint_version",
        "location_vocabulary_sha256",
        "token_vocabulary_sha256",
    }
)


def _location_vocabulary_digest(
    location_vocabulary: Sequence[str], feature_type: str
) -> Tensor:
    """Encode location-label semantics as a stable checkpoint tensor."""

    payload = json.dumps(
        {
            "feature_type": feature_type,
            "location_vocabulary": list(location_vocabulary),
        },
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return torch.tensor(list(hashlib.sha256(payload).digest()), dtype=torch.uint8)


@dataclass(frozen=True)
class LocationAnnotationSet:
    """Normalized annotations loaded from one source file."""

    source: Path
    sha256: str
    normalized_sha256: str
    locations: Mapping[str, Mapping[str, tuple[str, ...]]]

    def supports(self, feature_type: str) -> bool:
        """Return whether annotations can be applied to this modality."""

        modality = _normalize_feature_type(feature_type)
        return bool(self.locations.get(modality) or self.locations.get("all"))


class NoMatchingLocationAnnotationsError(ValueError):
    """Raised when a modality has annotations but none match its vocabulary."""


@dataclass(frozen=True)
class LocationIndex:
    """A token-index-aligned, padded subcellular-location lookup."""

    feature_type: str
    token_location_ids: Tensor
    location_vocabulary: tuple[str, ...]
    annotation_source: Path
    annotation_sha256: str
    normalized_annotation_sha256: str
    token_vocabulary_sha256: str
    token_count: int
    annotated_token_count: int
    annotation_feature_count: int
    unmatched_annotation_count: int
    ignored_special_annotation_count: int
    truncated_token_count: int
    max_locations_per_token: int

    @property
    def coverage(self) -> float:
        return self.annotated_token_count / self.token_count if self.token_count else 0.0

    def manifest(self) -> dict[str, Any]:
        """Return a JSON-serializable description of this lookup."""

        return {
            "schema_version": SCHEMA_VERSION,
            "feature_type": self.feature_type,
            "annotation_source": self.annotation_source.name,
            "annotation_source_sha256": self.annotation_sha256,
            "normalized_annotation_sha256": self.normalized_annotation_sha256,
            "token_vocabulary_sha256": self.token_vocabulary_sha256,
            "location_vocabulary": list(self.location_vocabulary),
            "token_count": self.token_count,
            "annotated_token_count": self.annotated_token_count,
            "coverage": self.coverage,
            "annotation_feature_count": self.annotation_feature_count,
            "unmatched_annotation_count": self.unmatched_annotation_count,
            "ignored_special_annotation_count": self.ignored_special_annotation_count,
            "truncated_token_count": self.truncated_token_count,
            "max_locations_per_token": self.max_locations_per_token,
        }

    def summary(self) -> str:
        ignored_special = (
            f"; {self.ignored_special_annotation_count:,} special-token "
            "annotation(s) ignored"
            if self.ignored_special_annotation_count
            else ""
        )
        return (
            f"{self.feature_type}: matched {self.annotated_token_count:,}/"
            f"{self.token_count:,} tokens ({self.coverage:.1%}); "
            f"{len(self.location_vocabulary) - 1:,} location categories; "
            f"SHA256={self.annotation_sha256[:12]}{ignored_special}"
        )


def _normalize_feature_type(value: Any) -> str:
    normalized = str(value).strip().casefold().replace("-", "_").replace(" ", "_")
    aliases = {
        "rna": "gene",
        "genes": "gene",
        "adt": "protein",
        "proteins": "protein",
        "surface_protein": "protein",
        "surface_proteins": "protein",
        "feature": "all",
        "both": "all",
        "*": "all",
        "": "all",
    }
    normalized = aliases.get(normalized, normalized)
    if normalized not in VALID_FEATURE_TYPES:
        raise ValueError(
            f"Unsupported feature_type {value!r}; expected 'gene' or 'protein'"
        )
    return normalized


def _normalize_location(value: Any) -> Optional[str]:
    location = _WHITESPACE.sub(" ", str(value).strip()).casefold()
    prefix = "subcellular location:"
    if location.startswith(prefix):
        location = location[len(prefix) :].strip()
    location = location.rstrip(".").strip()
    return None if location in _MISSING_LOCATIONS else location


def _locations_from_value(value: Any) -> tuple[str, ...]:
    if value is None:
        return ()
    raw_values: Sequence[Any]
    if isinstance(value, str):
        raw_values = _LOCATION_SPLIT.split(value)
    elif isinstance(value, Sequence) and not isinstance(value, (bytes, bytearray)):
        raw_values = value
    else:
        raw_values = (value,)

    normalized: set[str] = set()
    for raw_value in raw_values:
        if isinstance(raw_value, str):
            pieces = _LOCATION_SPLIT.split(raw_value)
        else:
            pieces = (raw_value,)
        for piece in pieces:
            location = _normalize_location(piece)
            if location is not None:
                normalized.add(location)
    return tuple(sorted(normalized))


def _merge_record(
    records: dict[str, dict[str, set[str]]],
    feature_type: Any,
    feature_id: Any,
    raw_locations: Any,
) -> None:
    modality = _normalize_feature_type(feature_type)
    feature = str(feature_id).strip()
    if not feature:
        raise ValueError("Subcellular-location annotation contains an empty feature_id")
    locations = _locations_from_value(raw_locations)
    if not locations:
        return
    records.setdefault(modality, {}).setdefault(feature, set()).update(locations)


def _load_json_annotations(path: Path) -> dict[str, dict[str, set[str]]]:
    with path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, Mapping) or not payload:
        raise ValueError(f"{path}: expected a non-empty JSON object")
    if "locations" in payload:
        payload = payload["locations"]
    if not isinstance(payload, Mapping) or not payload:
        raise ValueError(f"{path}: 'locations' must be a non-empty object")

    records: dict[str, dict[str, set[str]]] = {}
    modality_keys = {
        "gene", "genes", "rna", "protein", "proteins", "adt", "all", "both", "*"
    }
    is_modality_mapping = all(
        str(key).strip().casefold() in modality_keys and isinstance(value, Mapping)
        for key, value in payload.items()
    )

    if is_modality_mapping:
        for feature_type, feature_mapping in payload.items():
            if not isinstance(feature_mapping, Mapping):
                raise ValueError(f"{path}: {feature_type!r} must map feature IDs to locations")
            for feature_id, locations in feature_mapping.items():
                _merge_record(records, feature_type, feature_id, locations)
    else:
        for feature_id, locations in payload.items():
            _merge_record(records, "all", feature_id, locations)
    return records


def _find_column(fieldnames: Sequence[str], candidates: Sequence[str]) -> Optional[str]:
    normalized = {
        _WHITESPACE.sub("_", name.strip()).casefold(): name for name in fieldnames
    }
    for candidate in candidates:
        if candidate in normalized:
            return normalized[candidate]
    return None


def _load_tabular_annotations(path: Path) -> dict[str, dict[str, set[str]]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        lines = [
            line for line in handle
            if line.strip() and not line.lstrip().startswith("#")
        ]
    if not lines:
        raise ValueError(f"{path}: annotation file is empty")
    delimiter = "," if path.suffix.casefold() == ".csv" else "\t"
    reader = csv.DictReader(io.StringIO("".join(lines)), delimiter=delimiter)
    if not reader.fieldnames:
        raise ValueError(f"{path}: annotation file has no header")

    feature_type_column = _find_column(
        reader.fieldnames, ("feature_type", "modality", "feature_kind")
    )
    feature_id_column = _find_column(
        reader.fieldnames, ("feature_id", "feature", "token", "gene", "protein", "symbol")
    )
    location_column = _find_column(
        reader.fieldnames,
        ("subcellular_location", "location", "cellular_component", "go_cellular_component"),
    )
    if feature_id_column is None or location_column is None:
        raise ValueError(
            f"{path}: expected feature_id and subcellular_location columns; "
            f"found {reader.fieldnames}"
        )

    records: dict[str, dict[str, set[str]]] = {}
    for row_number, row in enumerate(reader, start=2):
        try:
            _merge_record(
                records,
                row[feature_type_column] if feature_type_column else "all",
                row[feature_id_column],
                row[location_column],
            )
        except (KeyError, ValueError) as exc:
            raise ValueError(f"{path}:{row_number}: {exc}") from exc
    return records


def load_location_annotations(path: Union[str, Path]) -> LocationAnnotationSet:
    """Load and normalize a JSON, TSV, or CSV annotation file."""

    source = Path(path).expanduser().resolve()
    if not source.is_file():
        raise FileNotFoundError(f"Subcellular-location annotation file not found: {source}")
    suffix = source.suffix.casefold()
    if suffix == ".json":
        mutable_records = _load_json_annotations(source)
    elif suffix in {".tsv", ".txt", ".csv"}:
        mutable_records = _load_tabular_annotations(source)
    else:
        raise ValueError(f"{source}: expected a .json, .tsv, .txt, or .csv file")
    if not mutable_records:
        raise ValueError(f"{source}: no usable subcellular-location annotations")

    records = MappingProxyType({
        modality: MappingProxyType({
            feature: tuple(sorted(locations))
            for feature, locations in sorted(features.items())
        })
        for modality, features in sorted(mutable_records.items())
    })
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    provisional = LocationAnnotationSet(
        source=source,
        sha256=digest,
        normalized_sha256="",
        locations=records,
    )
    normalized_digest = hashlib.sha256(
        _render_normalized_annotations(provisional).encode("utf-8")
    ).hexdigest()
    return LocationAnnotationSet(
        source=source,
        sha256=digest,
        normalized_sha256=normalized_digest,
        locations=records,
    )


def resolve_location_annotation_file(
    requested_path: Optional[Union[str, Path]],
    model_directory: Optional[Union[str, Path]] = None,
) -> Optional[Path]:
    """Resolve an explicit annotation or a sidecar stored with a checkpoint.

    An explicitly supplied path always wins.  Otherwise
    ``<model_directory>/subcellular_locations.tsv`` is used when present.
    Returning ``None`` keeps the original, location-unaware model path.
    """

    if requested_path is not None:
        path = Path(requested_path).expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(
                f"Subcellular-location annotation file not found: {path}"
            )
        return path
    if model_directory:
        model_directory = Path(model_directory).expanduser().resolve()
        candidate = model_directory / "subcellular_locations.tsv"
        manifest = model_directory / "subcellular_location_manifest.json"
        sidecar_exists = candidate.is_file()
        manifest_exists = manifest.is_file()
        if sidecar_exists != manifest_exists:
            raise FileNotFoundError(
                "Incomplete subcellular-location checkpoint metadata in "
                f"{model_directory}: both {candidate.name} and {manifest.name} "
                "are required for automatic recovery. Pass an explicit annotation "
                "file only when intentionally initializing a legacy checkpoint."
            )
        if sidecar_exists:
            try:
                manifest_payload = json.loads(manifest.read_text(encoding="utf-8"))
            except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise ValueError(
                    f"Invalid subcellular-location manifest: {manifest}"
                ) from exc
            if not isinstance(manifest_payload, Mapping):
                raise ValueError(
                    f"Invalid subcellular-location manifest: {manifest} must "
                    "contain a JSON object"
                )
            if manifest_payload.get("schema_version") != SCHEMA_VERSION:
                raise ValueError(
                    f"Unsupported subcellular-location manifest schema in "
                    f"{manifest}: expected {SCHEMA_VERSION}, found "
                    f"{manifest_payload.get('schema_version')!r}"
                )
            required_fields = {
                "normalized_sidecar_sha256",
                "source_annotation_sha256",
                "fusion",
                "fusion_scale",
                "location_embedding_init_std",
                "missing_location_behavior",
                "modalities",
            }
            missing_fields = sorted(required_fields - manifest_payload.keys())
            if missing_fields:
                raise ValueError(
                    f"Invalid subcellular-location manifest {manifest}: missing "
                    + ", ".join(missing_fields)
                )
            expected_digest = manifest_payload.get("normalized_sidecar_sha256")
            if not isinstance(expected_digest, str) or not re.fullmatch(
                r"[0-9a-f]{64}", expected_digest
            ):
                raise ValueError(
                    f"Invalid normalized_sidecar_sha256 in subcellular-location "
                    f"manifest: {manifest}"
                )
            source_digest = manifest_payload.get("source_annotation_sha256")
            if not isinstance(source_digest, str) or not re.fullmatch(
                r"[0-9a-f]{64}", source_digest
            ):
                raise ValueError(
                    f"Invalid source_annotation_sha256 in subcellular-location "
                    f"manifest: {manifest}"
                )
            modalities = manifest_payload.get("modalities")
            if not isinstance(modalities, list) or not modalities or not all(
                isinstance(modality, Mapping) for modality in modalities
            ):
                raise ValueError(
                    f"Invalid modalities in subcellular-location manifest: "
                    f"{manifest}"
                )
            actual_digest = hashlib.sha256(candidate.read_bytes()).hexdigest()
            if expected_digest != actual_digest:
                raise ValueError(
                    "Subcellular-location sidecar does not match its manifest in "
                    f"{model_directory}; refusing automatic recovery"
                )
            print(f"Using subcellular-location sidecar from {candidate}")
            return candidate
    return None


def ensure_location_artifacts_absent(
    output_directory: Union[str, Path],
) -> None:
    """Reject stale location metadata for a location-unaware output run."""

    output_directory = Path(output_directory).expanduser().resolve()
    existing = [
        output_directory / filename
        for filename in LOCATION_ARTIFACT_FILENAMES
        if (output_directory / filename).exists()
    ]
    if existing:
        paths = ", ".join(str(path) for path in existing)
        raise FileExistsError(
            "The current run has no subcellular-location annotation, but its "
            f"output directory contains location artifact(s): {paths}. Choose "
            "a fresh output directory instead of pairing a location-unaware "
            "checkpoint with stale metadata."
        )


def write_normalized_annotations(
    annotations: LocationAnnotationSet,
    output_path: Union[str, Path],
) -> Path:
    """Write normalized annotations without replacing incompatible metadata."""

    output = Path(output_path).expanduser().resolve()
    content = _render_normalized_annotations(annotations)
    _check_compatible_artifact(output, content)
    _write_artifact_if_missing(output, content)
    return output


def _render_normalized_annotations(annotations: LocationAnnotationSet) -> str:
    """Render the deterministic long-form annotation sidecar."""

    buffer = io.StringIO(newline="")
    writer = csv.writer(buffer, delimiter="\t", lineterminator="\n")
    writer.writerow(("feature_type", "feature_id", "subcellular_location"))
    for modality, features in sorted(annotations.locations.items()):
        for feature, locations in sorted(features.items()):
            for location in locations:
                writer.writerow((modality, feature, location))
    return buffer.getvalue()


def _check_compatible_artifact(output: Path, expected_content: str) -> None:
    """Reject reuse of an output directory with incompatible metadata."""

    if output.exists():
        if not output.is_file():
            raise FileExistsError(f"Artifact path exists but is not a file: {output}")
        existing_content = output.read_text(encoding="utf-8")
        if existing_content != expected_content:
            raise FileExistsError(
                f"Refusing to overwrite incompatible metadata at {output}; "
                "choose a different output directory"
            )


def _write_artifact_if_missing(output: Path, content: str) -> None:
    """Create an already-preflighted text artifact if it is absent."""

    if output.exists():
        return
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(content, encoding="utf-8")


def token_to_index_mapping(vocabulary: Any) -> dict[str, int]:
    """Extract a string-to-index mapping from dict, GeneVocab, or torchtext Vocab."""

    if isinstance(vocabulary, Mapping):
        raw_mapping = vocabulary
    elif hasattr(vocabulary, "get_stoi"):
        raw_mapping = vocabulary.get_stoi()
    elif hasattr(vocabulary, "get_itos"):
        raw_mapping = {token: index for index, token in enumerate(vocabulary.get_itos())}
    else:
        raise TypeError(
            "vocabulary must be a mapping or expose get_stoi()/get_itos()"
        )

    mapping: dict[str, int] = {}
    occupied_indices: dict[int, str] = {}
    for raw_token, raw_index in raw_mapping.items():
        token = str(raw_token)
        index = int(raw_index)
        if index < 0:
            raise ValueError(f"Negative token index for {token!r}: {index}")
        if token in mapping and mapping[token] != index:
            raise ValueError(
                f"Token {token!r} maps to both index {mapping[token]} and {index} "
                "after conversion to string"
            )
        if index in occupied_indices and occupied_indices[index] != token:
            raise ValueError(
                f"Token index {index} is shared by {occupied_indices[index]!r} and {token!r}"
            )
        mapping[token] = index
        occupied_indices[index] = token
    if not mapping:
        raise ValueError("Token vocabulary is empty")
    return mapping


def _token_vocabulary_digest(
    token_mapping: Mapping[str, int], num_token_slots: int
) -> Tensor:
    """Hash the complete token-to-index semantics for checkpoint validation."""

    tokens_by_index: list[Optional[str]] = [None] * num_token_slots
    for token, index in token_mapping.items():
        if index >= num_token_slots:
            raise ValueError(
                f"Token index {index} for {token!r} exceeds num_token_slots="
                f"{num_token_slots}"
            )
        tokens_by_index[index] = token
    payload = json.dumps(
        {
            "num_token_slots": num_token_slots,
            "tokens_by_index": tokens_by_index,
        },
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return torch.tensor(list(hashlib.sha256(payload).digest()), dtype=torch.uint8)


def _feature_identifier_match_key(value: Any) -> str:
    """Normalize only for annotation matching, never for vocabulary hashing."""

    return str(value).strip().casefold()


def build_location_index(
    vocabulary: Any,
    annotations: Union[LocationAnnotationSet, str, Path],
    feature_type: str,
    *,
    max_locations_per_token: int = 8,
    num_token_slots: Optional[int] = None,
) -> LocationIndex:
    """Align feature annotations to integer token IDs.

    ``max_locations_per_token=0`` disables truncation.  Ordering is fully
    deterministic and does not depend on annotation row order.
    """

    modality = _normalize_feature_type(feature_type)
    if modality == "all":
        raise ValueError("build_location_index requires feature_type='gene' or 'protein'")
    if max_locations_per_token < 0:
        raise ValueError("max_locations_per_token must be non-negative")
    annotation_set = (
        annotations
        if isinstance(annotations, LocationAnnotationSet)
        else load_location_annotations(annotations)
    )
    token_mapping = token_to_index_mapping(vocabulary)

    selected_annotations: dict[str, set[str]] = {}
    for source_modality in ("all", modality):
        for feature, locations in annotation_set.locations.get(source_modality, {}).items():
            selected_annotations.setdefault(feature, set()).update(locations)
    if not selected_annotations:
        raise ValueError(
            f"{annotation_set.source}: no annotations for feature_type={modality!r}"
        )

    normalized_tokens: dict[str, list[str]] = {}
    for token in token_mapping:
        normalized_tokens.setdefault(
            _feature_identifier_match_key(token), []
        ).append(token)

    matched: dict[int, tuple[str, ...]] = {}
    unmatched = 0
    ignored_special = 0
    truncated_token_indices: set[int] = set()
    for feature, feature_locations in sorted(selected_annotations.items()):
        match_key = _feature_identifier_match_key(feature)
        if match_key in _SPECIAL_TOKEN_MATCH_KEYS:
            ignored_special += 1
            continue
        token = feature if feature in token_mapping else None
        if token is None:
            candidates = normalized_tokens.get(match_key, ())
            if len(candidates) == 1:
                token = candidates[0]
        if token is None:
            unmatched += 1
            continue
        token_index = token_mapping[token]
        locations = sorted(feature_locations)
        if max_locations_per_token and len(locations) > max_locations_per_token:
            locations = locations[:max_locations_per_token]
            truncated_token_indices.add(token_index)
        combined = set(matched.get(token_index, ()))
        combined.update(locations)
        combined_locations = sorted(combined)
        if max_locations_per_token and len(combined_locations) > max_locations_per_token:
            combined_locations = combined_locations[:max_locations_per_token]
            truncated_token_indices.add(token_index)
        matched[token_index] = tuple(combined_locations)

    if not matched:
        ignored_suffix = (
            f"; ignored {ignored_special} special-token annotation(s)"
            if ignored_special
            else ""
        )
        raise NoMatchingLocationAnnotationsError(
            f"{annotation_set.source}: none of the {modality} annotations match "
            f"the token vocabulary{ignored_suffix}"
        )

    location_vocabulary = (NO_LOCATION,) + tuple(
        sorted({location for locations in matched.values() for location in locations})
    )
    location_to_index = {
        location: index for index, location in enumerate(location_vocabulary)
    }
    width = max(len(locations) for locations in matched.values())
    minimum_token_slots = max(token_mapping.values()) + 1
    token_slot_count = minimum_token_slots if num_token_slots is None else num_token_slots
    if token_slot_count < minimum_token_slots:
        raise ValueError(
            f"num_token_slots={token_slot_count} cannot hold token index "
            f"{minimum_token_slots - 1}"
        )
    token_location_ids = torch.zeros(
        (token_slot_count, max(width, 1)), dtype=torch.int32
    )
    for token_index, locations in matched.items():
        location_ids = [location_to_index[location] for location in locations]
        token_location_ids[token_index, : len(location_ids)] = torch.tensor(
            location_ids, dtype=torch.int32
        )

    return LocationIndex(
        feature_type=modality,
        token_location_ids=token_location_ids,
        location_vocabulary=location_vocabulary,
        annotation_source=annotation_set.source,
        annotation_sha256=annotation_set.sha256,
        normalized_annotation_sha256=annotation_set.normalized_sha256,
        token_vocabulary_sha256=bytes(
            _token_vocabulary_digest(token_mapping, token_slot_count).tolist()
        ).hex(),
        token_count=len(token_mapping),
        annotated_token_count=len(matched),
        annotation_feature_count=len(selected_annotations),
        unmatched_annotation_count=unmatched,
        ignored_special_annotation_count=ignored_special,
        truncated_token_count=len(truncated_token_indices),
        max_locations_per_token=max_locations_per_token,
    )


class LocationAwareEmbedding(nn.Embedding):
    """An ``nn.Embedding`` that adds mean-pooled location embeddings.

    The class preserves the original parameter name ``weight``.  Therefore,
    old checkpoints still load their token weights without key rewriting.  Its
    loader supplies initialized values only for the new location-specific
    state when reading a legacy checkpoint.  Location-aware checkpoints also
    persist their token lookup, fusion settings, and digests of both ordered
    token and location vocabularies.  Loading refuses to combine learned
    location rows with different token semantics, sidecars, or fusion
    configurations.
    """

    def __init__(
        self,
        base_embedding: nn.Embedding,
        token_location_ids: Tensor,
        num_locations: int,
        *,
        token_vocabulary_sha256: str,
        fusion_scale: float = 1.0,
        init_std: float = 0.0,
        location_vocabulary: Optional[Sequence[str]] = None,
        feature_type: str = "all",
        max_locations_per_token: Optional[int] = None,
    ) -> None:
        if not isinstance(base_embedding, nn.Embedding):
            raise TypeError("base_embedding must be torch.nn.Embedding")
        if token_location_ids.ndim != 2:
            raise ValueError("token_location_ids must have shape [num_tokens, max_locations]")
        if token_location_ids.shape[0] != base_embedding.num_embeddings:
            raise ValueError(
                "token_location_ids rows must equal the base embedding vocabulary size "
                f"({token_location_ids.shape[0]} != {base_embedding.num_embeddings})"
            )
        if num_locations < 2:
            raise ValueError("num_locations must include <no_location> and at least one location")
        if not torch.isfinite(torch.tensor(init_std)) or init_std < 0:
            raise ValueError("init_std must be finite and non-negative")
        if not torch.isfinite(torch.tensor(fusion_scale)):
            raise ValueError("fusion_scale must be finite")
        if not isinstance(token_vocabulary_sha256, str):
            raise TypeError("token_vocabulary_sha256 must be a hexadecimal string")
        try:
            token_vocabulary_digest = bytes.fromhex(token_vocabulary_sha256)
        except ValueError as exc:
            raise ValueError(
                "token_vocabulary_sha256 must be a hexadecimal SHA-256 digest"
            ) from exc
        if len(token_vocabulary_digest) != hashlib.sha256().digest_size:
            raise ValueError(
                "token_vocabulary_sha256 must be a 64-character SHA-256 digest"
            )
        modality = _normalize_feature_type(feature_type)
        if location_vocabulary is None:
            normalized_vocabulary = (NO_LOCATION,) + tuple(
                f"<location_{index}>" for index in range(1, num_locations)
            )
        else:
            normalized_vocabulary = tuple(str(value) for value in location_vocabulary)
            if len(normalized_vocabulary) != num_locations:
                raise ValueError(
                    "location_vocabulary length must equal num_locations "
                    f"({len(normalized_vocabulary)} != {num_locations})"
                )
            if normalized_vocabulary[0] != NO_LOCATION:
                raise ValueError(
                    f"location_vocabulary[0] must be {NO_LOCATION!r}"
                )
            if any(not value for value in normalized_vocabulary):
                raise ValueError("location_vocabulary contains an empty label")
            if len(set(normalized_vocabulary)) != len(normalized_vocabulary):
                raise ValueError("location_vocabulary contains duplicate labels")
        if max_locations_per_token is None:
            configured_max_locations = int(token_location_ids.shape[1])
        else:
            configured_max_locations = int(max_locations_per_token)
        if configured_max_locations < 0:
            raise ValueError("max_locations_per_token must be non-negative")

        super().__init__(
            base_embedding.num_embeddings,
            base_embedding.embedding_dim,
            padding_idx=base_embedding.padding_idx,
            max_norm=base_embedding.max_norm,
            norm_type=base_embedding.norm_type,
            scale_grad_by_freq=base_embedding.scale_grad_by_freq,
            sparse=base_embedding.sparse,
        )
        # Keep the exact Parameter object so optimizer/state-dict behavior for
        # the original token embedding remains unchanged.
        self.weight = base_embedding.weight
        device = self.weight.device
        dtype = self.weight.dtype
        self.location_vocabulary = normalized_vocabulary
        self.location_feature_type = modality
        ids = token_location_ids.detach().clone().to(
            device=device, dtype=torch.int32
        )
        if ids.numel() and (ids.min().item() < 0 or ids.max().item() >= num_locations):
            raise ValueError("token_location_ids contains an out-of-range location ID")
        # Persist the effective lookup and fusion configuration.  The ordered
        # label strings are represented by a stable digest so a checkpoint
        # cannot silently reinterpret a learned location row through a
        # different sidecar.
        self.register_buffer("token_location_ids", ids, persistent=True)
        self.register_buffer(
            "fusion_scale",
            torch.tensor(float(fusion_scale), device=device, dtype=torch.float64),
            persistent=True,
        )
        self.register_buffer(
            "max_locations_per_token",
            torch.tensor(configured_max_locations, device=device, dtype=torch.int64),
            persistent=True,
        )
        self.register_buffer(
            "location_checkpoint_version",
            torch.tensor(LOCATION_CHECKPOINT_VERSION, device=device, dtype=torch.int64),
            persistent=True,
        )
        self.register_buffer(
            "location_vocabulary_sha256",
            _location_vocabulary_digest(normalized_vocabulary, modality).to(device),
            persistent=True,
        )
        self.register_buffer(
            "token_vocabulary_sha256",
            torch.tensor(
                list(token_vocabulary_digest), device=device, dtype=torch.uint8
            ),
            persistent=True,
        )
        self.location_embedding = nn.Embedding(
            num_locations, self.embedding_dim, padding_idx=0
        ).to(device=device, dtype=dtype)
        with torch.no_grad():
            if init_std == 0:
                self.location_embedding.weight.zero_()
            else:
                self.location_embedding.weight.normal_(mean=0.0, std=init_std)
                self.location_embedding.weight[0].zero_()

    def forward(self, input: Tensor) -> Tensor:
        token_embeddings = super().forward(input)
        location_ids = self.token_location_ids[input].to(dtype=torch.long)
        valid = location_ids.ne(0)
        # embedding_bag performs the reduction without materializing a
        # [batch, sequence, locations, embedding_dim] tensor.  That temporary
        # can otherwise approach a gigabyte for typical RNA batches.
        flat_location_ids = location_ids.reshape(-1, location_ids.shape[-1])
        pooled = F.embedding_bag(
            flat_location_ids,
            self.location_embedding.weight,
            mode="sum",
            sparse=self.location_embedding.sparse,
            padding_idx=0,
        ).reshape(*input.shape, self.embedding_dim)
        counts = valid.sum(dim=-1, keepdim=True).clamp_min(1).to(pooled.dtype)
        pooled = pooled / counts
        return token_embeddings + self.fusion_scale * pooled

    def _load_from_state_dict(
        self,
        state_dict: dict[str, Tensor],
        prefix: str,
        local_metadata: dict[str, Any],
        strict: bool,
        missing_keys: list[str],
        unexpected_keys: list[str],
        error_msgs: list[str],
    ) -> None:
        location_weight_key = prefix + "location_embedding.weight"
        metadata = {
            prefix + "token_location_ids": self.token_location_ids,
            prefix + "fusion_scale": self.fusion_scale,
            prefix + "max_locations_per_token": self.max_locations_per_token,
            prefix + "location_checkpoint_version": self.location_checkpoint_version,
            prefix + "location_vocabulary_sha256": self.location_vocabulary_sha256,
            prefix + "token_vocabulary_sha256": self.token_vocabulary_sha256,
        }
        has_location_weight = location_weight_key in state_dict
        present_metadata = [key for key in metadata if key in state_dict]

        # A legacy nn.Embedding checkpoint contains neither learned location
        # weights nor location metadata.  A checkpoint stripped of all new
        # state is indistinguishable, so warn before supplying the currently
        # configured state to preserve strict legacy compatibility.
        if not has_location_weight and not present_metadata:
            warnings.warn(
                "Checkpoint has no subcellular-location state; treating it as a "
                "legacy checkpoint and retaining the target model's initialized "
                "location state. If location state was stripped from a trained "
                "checkpoint, its learned location information cannot be recovered.",
                UserWarning,
                stacklevel=3,
            )
            state_dict[location_weight_key] = (
                self.location_embedding.weight.detach().clone()
            )
            for key, value in metadata.items():
                state_dict[key] = value.detach().clone()
        else:
            missing_metadata = [key for key in metadata if key not in state_dict]
            mismatch_names: list[str] = []
            if not has_location_weight:
                mismatch_names.append("location_embedding.weight is missing")
            if missing_metadata:
                mismatch_names.append(
                    "reproducibility metadata is incomplete (missing "
                    + ", ".join(key[len(prefix) :] for key in missing_metadata)
                    + ")"
                )

            def same_tensor(checkpoint_value: Any, expected: Tensor) -> bool:
                if not isinstance(checkpoint_value, Tensor):
                    return False
                if checkpoint_value.shape != expected.shape:
                    return False
                return torch.equal(
                    checkpoint_value.detach().cpu().to(dtype=expected.dtype),
                    expected.detach().cpu(),
                )

            if not missing_metadata:
                checks = (
                    ("token_location_ids", self.token_location_ids),
                    ("fusion_scale", self.fusion_scale),
                    ("max_locations_per_token", self.max_locations_per_token),
                    ("location_checkpoint_version", self.location_checkpoint_version),
                    ("location_vocabulary", self.location_vocabulary_sha256),
                    ("token_vocabulary", self.token_vocabulary_sha256),
                )
                for name, expected in checks:
                    checkpoint_key = prefix + {
                        "location_vocabulary": "location_vocabulary_sha256",
                        "token_vocabulary": "token_vocabulary_sha256",
                    }.get(name, name)
                    if not same_tensor(state_dict[checkpoint_key], expected):
                        mismatch_names.append(f"{name} differs")

            if mismatch_names:
                display_prefix = prefix or "<root>"
                error_msgs.append(
                    "Subcellular-location checkpoint configuration mismatch at "
                    f"{display_prefix!r}: "
                    + "; ".join(mismatch_names)
                    + ". Refusing to load learned location weights with a "
                    "different sidecar, token/location vocabulary, fusion scale, "
                    "or max-locations setting."
                )
                # Avoid replacing the configured semantic state before
                # load_state_dict raises the error.  This also suppresses less
                # actionable size-mismatch noise for metadata tensors.
                state_dict[location_weight_key] = (
                    self.location_embedding.weight.detach().clone()
                )
                for key, value in metadata.items():
                    state_dict[key] = value.detach().clone()
        super()._load_from_state_dict(
            state_dict,
            prefix,
            local_metadata,
            strict,
            missing_keys,
            unexpected_keys,
            error_msgs,
        )


def _target_location_state_groups(module: nn.Module) -> dict[str, frozenset[str]]:
    """Return exact state keys owned by each location-aware embedding."""

    groups: dict[str, frozenset[str]] = {}
    for module_name, child in module.named_modules():
        if not isinstance(child, LocationAwareEmbedding):
            continue
        prefix = f"{module_name}." if module_name else ""
        groups[module_name or "<root>"] = frozenset(
            prefix + state_name for state_name in _LOCATION_STATE_NAMES
        )
    return groups


def _target_unconfigured_location_signatures(module: nn.Module) -> frozenset[str]:
    """Return distinctive location keys that would wrap plain embeddings."""

    signatures: set[str] = set()
    location_aware_names = {
        module_name
        for module_name, child in module.named_modules()
        if isinstance(child, LocationAwareEmbedding)
    }
    for module_name, child in module.named_modules():
        if not isinstance(child, nn.Embedding) or isinstance(
            child, LocationAwareEmbedding
        ):
            continue
        if any(
            not owner or module_name.startswith(owner + ".")
            for owner in location_aware_names
        ):
            continue
        prefix = f"{module_name}." if module_name else ""
        signatures.update(prefix + state_name for state_name in _LOCATION_STATE_NAMES)
    return frozenset(signatures)


def _tensor_mappings_identical(
    first: Mapping[str, Tensor], second: Mapping[str, Tensor]
) -> bool:
    """Compare projected checkpoint branches exactly, including NaN positions."""

    if first.keys() != second.keys():
        return False
    for key, first_value in first.items():
        second_value = second[key]
        if (
            first_value.shape != second_value.shape
            or first_value.dtype != second_value.dtype
        ):
            return False
        first_cpu = first_value.detach().cpu()
        second_cpu = second_value.detach().cpu()
        if torch.equal(first_cpu, second_cpu):
            continue
        if not (
            (first_cpu.is_floating_point() or first_cpu.is_complex())
            and torch.allclose(
                first_cpu, second_cpu, rtol=0.0, atol=0.0, equal_nan=True
            )
        ):
            return False
    return True


def load_component_state_dict(
    module: nn.Module,
    checkpoint: Mapping[str, Any],
    component_name: str,
    *,
    allow_partial: bool = False,
    allow_legacy_location: bool = False,
) -> dict[str, Any]:
    """Load one component from common direct and distributed checkpoints.

    Checkpoints produced by the training scripts have historically used four
    key layouts: direct component keys, ``module.`` keys, ``<component>.``
    keys, and ``module.<component>.`` keys.  Each layout is scored by the
    completeness of location state and then by the number of keys that exist
    in ``module.state_dict()`` *and* have the same shape.  Only tensors from
    the highest-scoring layout are loaded; conflicting tied layouts are
    rejected.

    By default, missing or shape-incompatible pre-existing model tensors are
    rejected.  The only implicit exception is wholly absent location state,
    which is treated as a legacy checkpoint with an explicit warning and
    initialized compatibly by :class:`LocationAwareEmbedding` when
    ``allow_legacy_location=True``. Callers
    intentionally transferring across architectures may set
    ``allow_partial=True``; all missing keys are still reported.  A checkpoint
    with no compatible tensors is always rejected.
    """

    if not isinstance(module, nn.Module):
        raise TypeError("module must be a torch.nn.Module")
    component_name = str(component_name).strip().strip(".")
    if not component_name:
        raise ValueError("component_name must be non-empty")
    if not isinstance(checkpoint, Mapping):
        raise TypeError("checkpoint must be a state-dict mapping")

    checkpoint_state: Mapping[str, Any] = checkpoint
    for container_key in ("state_dict", "model_state_dict"):
        nested_state = checkpoint.get(container_key)
        if isinstance(nested_state, Mapping):
            checkpoint_state = nested_state
            break

    target_state = module.state_dict()
    target_location_groups = _target_location_state_groups(module)
    target_location_keys = frozenset(
        key for group in target_location_groups.values() for key in group
    )
    unconfigured_location_signatures = _target_unconfigured_location_signatures(
        module
    )
    prefix_candidates = (
        ("direct", ""),
        ("module.", "module."),
        (f"{component_name}.", f"{component_name}."),
        (
            f"module.{component_name}.",
            f"module.{component_name}.",
        ),
    )
    scored_candidates: list[
        tuple[str, dict[str, Tensor], dict[str, Tensor]]
    ] = []
    for label, prefix in prefix_candidates:
        compatible: dict[str, Tensor] = {}
        location_state: dict[str, Tensor] = {}
        for checkpoint_key, checkpoint_value in checkpoint_state.items():
            if not isinstance(checkpoint_key, str) or not isinstance(
                checkpoint_value, Tensor
            ):
                continue
            if prefix:
                if not checkpoint_key.startswith(prefix):
                    continue
                target_key = checkpoint_key[len(prefix) :]
            else:
                target_key = checkpoint_key
            if (
                target_key in target_location_keys
                or target_key in unconfigured_location_signatures
            ):
                location_state[target_key] = checkpoint_value
            target_value = target_state.get(target_key)
            if target_value is None or target_value.shape != checkpoint_value.shape:
                continue
            compatible[target_key] = checkpoint_value
        scored_candidates.append((label, compatible, location_state))

    highest_location_coverage = max(
        len(candidate[2]) for candidate in scored_candidates
    )
    semantic_candidates = [
        candidate
        for candidate in scored_candidates
        if len(candidate[2]) == highest_location_coverage
    ]
    highest_score = max(len(candidate[1]) for candidate in semantic_candidates)
    if highest_score == 0:
        scores = ", ".join(
            f"{label}={len(candidate)}"
            for label, candidate, _ in scored_candidates
        )
        raise RuntimeError(
            f"Checkpoint has no compatible tensors for component "
            f"{component_name!r} ({scores})"
        )
    highest_scoring = [
        candidate
        for candidate in semantic_candidates
        if len(candidate[1]) == highest_score
    ]
    selected_label, selected_state, selected_location_state = highest_scoring[0]
    selected_payload = dict(selected_state)
    selected_payload.update(selected_location_state)
    conflicting_labels: list[str] = []
    for candidate_label, candidate_state, candidate_location_state in highest_scoring[1:]:
        candidate_payload = dict(candidate_state)
        candidate_payload.update(candidate_location_state)
        if not _tensor_mappings_identical(selected_payload, candidate_payload):
            conflicting_labels.append(candidate_label)
    if conflicting_labels:
        tied_labels = ", ".join(
            repr(label) for label in (selected_label, *conflicting_labels)
        )
        raise RuntimeError(
            f"Ambiguous checkpoint prefix layouts for component {component_name!r}: "
            f"{tied_labels} each match {highest_score} tensors but contain "
            "different projected keys or tensor values. Keep only one layout or "
            "make the duplicated branches identical."
        )

    target_has_location_state = bool(target_location_groups)
    checkpoint_has_location_state = bool(selected_location_state)
    if checkpoint_has_location_state and not target_has_location_state:
        raise RuntimeError(
            f"Checkpoint component {component_name!r} contains trained "
            "subcellular-location state, but the target model has no "
            "location-aware embedding. Provide the checkpoint's exact "
            "subcellular_locations.tsv sidecar (or an equivalent explicit "
            "--subcellular-location-file) before loading."
        )

    # Keep location metadata even when its shape differs.  The embedding's
    # load hook can then issue a semantic sidecar/configuration error instead
    # of the generic partial-load behavior used for historical base weights.
    state_to_load = dict(selected_state)
    if target_has_location_state:
        state_to_load.update(selected_location_state)

    matched_keys = tuple(sorted(selected_state))
    missing_keys = tuple(sorted(set(target_state) - set(selected_state)))
    missing_nonlocation_keys = tuple(
        key for key in missing_keys if key not in target_location_keys
    )
    if missing_nonlocation_keys and not allow_partial:
        preview = ", ".join(missing_nonlocation_keys[:8])
        suffix = ", ..." if len(missing_nonlocation_keys) > 8 else ""
        raise RuntimeError(
            f"Checkpoint component {component_name!r} is incomplete or shape-"
            f"incompatible for the target model; missing keys: {preview}{suffix}. "
            "Set allow_partial=True only for an intentional cross-architecture "
            "transfer."
        )
    legacy_location_embeddings = tuple(
        owner
        for owner, group_keys in target_location_groups.items()
        if not group_keys.intersection(selected_location_state)
    )
    legacy_location_state_keys = tuple(
        sorted(
            key
            for owner in legacy_location_embeddings
            for key in target_location_groups[owner]
        )
    )
    legacy_location_keys = tuple(
        key
        for key in legacy_location_state_keys
        if key.endswith("location_embedding.weight")
    )
    legacy_location_checkpoint = bool(legacy_location_embeddings)
    if legacy_location_checkpoint and not allow_legacy_location:
        raise RuntimeError(
            f"Checkpoint component {component_name!r} is missing required "
            "subcellular-location state for "
            + ", ".join(legacy_location_embeddings)
            + ". Automatic sidecar recovery only accepts a complete "
            "location-aware checkpoint; use an explicit annotation option to "
            "initialize a genuinely legacy checkpoint."
        )
    incompatible = module.load_state_dict(state_to_load, strict=False)
    if incompatible.unexpected_keys:
        raise RuntimeError(
            f"Unexpected keys while loading component {component_name!r}: "
            f"{incompatible.unexpected_keys}"
        )

    print(
        f"Loaded {component_name} checkpoint using {selected_label!r}: "
        f"matched {len(matched_keys)}/{len(target_state)} tensors; "
        f"missing {len(missing_keys)}"
    )
    if missing_keys:
        preview = ", ".join(missing_keys[:8])
        suffix = ", ..." if len(missing_keys) > 8 else ""
        print(f"Missing {component_name} checkpoint keys: {preview}{suffix}")
    if legacy_location_checkpoint:
        print(
            f"Warning: {component_name} checkpoint contains no subcellular-location "
            f"state for {', '.join(legacy_location_embeddings)}; initialized "
            f"{len(legacy_location_state_keys)} target location tensor(s) for "
            "legacy-checkpoint compatibility. Learned location information cannot "
            "be recovered if those tensors were stripped."
        )

    return {
        "prefix": selected_label,
        "matched_keys": matched_keys,
        "missing_keys": missing_keys,
        "missing_nonlocation_keys": missing_nonlocation_keys,
        "legacy_location_keys": legacy_location_keys,
        "legacy_location_state_keys": legacy_location_state_keys,
        "legacy_location_embeddings": legacy_location_embeddings,
        "legacy_location_checkpoint": legacy_location_checkpoint,
    }


def checkpoint_contains_component(
    checkpoint: Mapping[str, Any],
    component_name: str,
) -> bool:
    """Return whether a combined checkpoint explicitly names a component.

    Direct state dictionaries are intentionally not guessed here because a
    bare key such as ``encoder.weight`` does not identify which component it
    belongs to. Combined checkpoints written by this repository use named
    branches such as ``rna_model``, ``adt_model``, and ``celltype_head``,
    optionally below ``module``.
    """

    if not isinstance(checkpoint, Mapping):
        raise TypeError("checkpoint must be a state-dict mapping")
    component_name = str(component_name).strip().strip(".")
    if not component_name:
        raise ValueError("component_name must be non-empty")

    checkpoint_state: Mapping[str, Any] = checkpoint
    for container_key in ("state_dict", "model_state_dict"):
        nested_state = checkpoint.get(container_key)
        if isinstance(nested_state, Mapping):
            checkpoint_state = nested_state
            break
    prefixes = (f"{component_name}.", f"module.{component_name}.")
    return any(
        isinstance(key, str) and key.startswith(prefixes)
        for key in checkpoint_state
    )


def _resolve_parent_and_attribute(module: nn.Module, attribute_path: str) -> tuple[nn.Module, str]:
    parts = attribute_path.split(".")
    if not parts or any(not part for part in parts):
        raise ValueError(f"Invalid embedding attribute path: {attribute_path!r}")
    parent = module
    for part in parts[:-1]:
        child = getattr(parent, part, None)
        if not isinstance(child, nn.Module):
            raise AttributeError(
                f"{type(parent).__name__}.{part} is not an nn.Module while resolving "
                f"{attribute_path!r}"
            )
        parent = child
    return parent, parts[-1]


def attach_location_embedding(
    module: nn.Module,
    attribute_path: str,
    vocabulary: Any,
    annotations: Union[LocationAnnotationSet, str, Path],
    feature_type: str,
    *,
    fusion_scale: float = 1.0,
    init_std: float = 0.0,
    max_locations_per_token: int = 8,
) -> LocationIndex:
    """Replace a token embedding with a location-aware compatible subclass."""

    parent, attribute = _resolve_parent_and_attribute(module, attribute_path)
    base_embedding = getattr(parent, attribute, None)
    if isinstance(base_embedding, LocationAwareEmbedding):
        raise ValueError(f"{attribute_path!r} is already location-aware")
    if not isinstance(base_embedding, nn.Embedding):
        raise TypeError(f"{attribute_path!r} does not resolve to torch.nn.Embedding")
    location_index = build_location_index(
        vocabulary,
        annotations,
        feature_type,
        max_locations_per_token=max_locations_per_token,
        num_token_slots=base_embedding.num_embeddings,
    )
    wrapped = LocationAwareEmbedding(
        base_embedding,
        location_index.token_location_ids,
        len(location_index.location_vocabulary),
        token_vocabulary_sha256=location_index.token_vocabulary_sha256,
        fusion_scale=fusion_scale,
        init_std=init_std,
        location_vocabulary=location_index.location_vocabulary,
        feature_type=location_index.feature_type,
        max_locations_per_token=location_index.max_locations_per_token,
    )
    setattr(parent, attribute, wrapped)
    print(f"Enabled subcellular-location embedding ({location_index.summary()})")
    return location_index


def add_subcellular_location_arguments(parser: Any) -> None:
    """Add the shared, optional location arguments to an ArgumentParser."""

    group = parser.add_argument_group("subcellular-location embedding")
    group.add_argument(
        "--subcellular-location-file",
        "--subcellular_location_file",
        dest="subcellular_location_file",
        help=(
            "JSON/TSV/CSV mapping standardized gene/protein IDs to subcellular "
            "locations. If omitted, a sidecar in --load_model is used when present."
        ),
    )
    group.add_argument(
        "--location-embedding-scale",
        "--location_embedding_scale",
        dest="location_embedding_scale",
        type=float,
        default=1.0,
        help="Fixed multiplier applied to the mean location embedding (default: 1).",
    )
    group.add_argument(
        "--location-init-std",
        "--location_init_std",
        dest="location_init_std",
        type=float,
        default=0.0,
        help=(
            "Normal initialization standard deviation for new location weights. "
            "The default 0 preserves legacy-checkpoint outputs at step zero."
        ),
    )
    group.add_argument(
        "--max-locations-per-feature",
        "--max_locations_per_feature",
        dest="max_locations_per_feature",
        type=int,
        default=8,
        help="Maximum locations retained per feature; use 0 for unlimited (default: 8).",
    )


def configure_model_location_embeddings(
    annotation_file: Union[str, Path],
    *,
    gene_model: Optional[nn.Module] = None,
    gene_vocabulary: Any = None,
    protein_model: Optional[nn.Module] = None,
    protein_vocabulary: Any = None,
    fusion_scale: float = 1.0,
    init_std: float = 0.0,
    max_locations_per_feature: int = 8,
) -> Tuple[LocationAnnotationSet, List[LocationIndex]]:
    """Attach every applicable modality in one model-construction step."""

    annotations = load_location_annotations(annotation_file)
    configured: List[LocationIndex] = []
    requested_modalities: List[str] = []
    targets = (
        ("gene", gene_model, gene_vocabulary, "encoder.embedding"),
        ("protein", protein_model, protein_vocabulary, "adt_model.token_emb"),
    )
    for modality, model, vocabulary, embedding_path in targets:
        if model is None:
            continue
        requested_modalities.append(modality)
        if vocabulary is None:
            raise ValueError(f"{modality}_vocabulary is required when {modality}_model is set")
        if not annotations.supports(modality):
            print(
                f"Warning: {annotations.source} has no {modality} annotations; "
                "that modality keeps its original token embedding."
            )
            continue
        try:
            configured.append(
                attach_location_embedding(
                    model,
                    embedding_path,
                    vocabulary,
                    annotations,
                    modality,
                    fusion_scale=fusion_scale,
                    init_std=init_std,
                    max_locations_per_token=max_locations_per_feature,
                )
            )
        except NoMatchingLocationAnnotationsError:
            # ``feature_type=all`` intentionally offers the same records to
            # both vocabularies.  It is normal for a gene-only identifier to
            # have no ADT-token match (or vice versa); keep that branch's
            # original embedding while still enabling the matching branch.
            # An explicitly modality-specific section, however, represents a
            # curation/mapping error and must not be silently discarded.
            if annotations.locations.get(modality):
                raise
            print(
                f"Warning: {annotations.source} has {modality} annotations but "
                f"none match the {modality} token vocabulary; that modality "
                "keeps its original token embedding."
            )
    if not requested_modalities:
        raise ValueError("At least one gene_model or protein_model must be provided")
    if not configured:
        raise ValueError(
            f"{annotations.source}: no annotations apply to requested modalities "
            f"{requested_modalities}"
        )
    return annotations, configured


def save_location_artifacts(
    annotations: LocationAnnotationSet,
    location_indices: Sequence[LocationIndex],
    output_directory: Union[str, Path],
    *,
    fusion_scale: float = 1.0,
    init_std: float = 0.0,
) -> Tuple[Path, Path]:
    """Save immutable, mutually compatible sidecar and manifest artifacts."""

    output_directory = Path(output_directory).expanduser().resolve()
    if not location_indices:
        raise ValueError("At least one LocationIndex is required")
    for location_index in location_indices:
        if (
            location_index.annotation_source != annotations.source
            or location_index.annotation_sha256 != annotations.sha256
            or location_index.normalized_annotation_sha256
            != annotations.normalized_sha256
        ):
            raise ValueError(
                "LocationIndex does not originate from the supplied annotation "
                f"set ({location_index.feature_type})"
            )
    annotation_output = output_directory / "subcellular_locations.tsv"
    manifest_output = output_directory / "subcellular_location_manifest.json"
    artifact_exists = (annotation_output.exists(), manifest_output.exists())
    if any(artifact_exists) and not all(artifact_exists):
        raise FileExistsError(
            "Refusing to use an incomplete subcellular-location artifact set in "
            f"{output_directory}; choose a fresh output directory"
        )
    if not any(artifact_exists) and output_directory.is_dir():
        existing_checkpoints = sorted(output_directory.glob("*.pt"))
        if existing_checkpoints:
            raise FileExistsError(
                "Refusing to add subcellular-location metadata beside existing "
                f"checkpoint {existing_checkpoints[0]}; choose a fresh output "
                "directory so the sidecar and model cannot be mismatched"
            )
    annotation_content = _render_normalized_annotations(annotations)
    manifest_content = _render_location_manifest(
        location_indices,
        fusion_scale=fusion_scale,
        init_std=init_std,
    )

    # Validate both files before creating either one.  This prevents a failed
    # restart from replacing the sidecar of an existing location-aware model.
    _check_compatible_artifact(annotation_output, annotation_content)
    _check_compatible_artifact(manifest_output, manifest_content)
    _write_artifact_if_missing(annotation_output, annotation_content)
    _write_artifact_if_missing(manifest_output, manifest_content)
    print(f"Saved subcellular-location sidecar to {annotation_output}")
    print(f"Saved subcellular-location manifest to {manifest_output}")
    return annotation_output, manifest_output


def write_location_manifest(
    location_indices: Sequence[LocationIndex],
    output_path: Union[str, Path],
    *,
    fusion_scale: float = 1.0,
    init_std: float = 0.0,
) -> Path:
    """Write a manifest without replacing incompatible metadata."""

    output = Path(output_path).expanduser().resolve()
    content = _render_location_manifest(
        location_indices,
        fusion_scale=fusion_scale,
        init_std=init_std,
    )
    _check_compatible_artifact(output, content)
    _write_artifact_if_missing(output, content)
    return output


def _render_location_manifest(
    location_indices: Sequence[LocationIndex],
    *,
    fusion_scale: float = 1.0,
    init_std: float = 0.0,
) -> str:
    """Render annotation hashes, vocabularies, and coverage metadata."""

    if not location_indices:
        raise ValueError("At least one LocationIndex is required")
    provenance = {
        (
            location_index.annotation_source,
            location_index.annotation_sha256,
            location_index.normalized_annotation_sha256,
        )
        for location_index in location_indices
    }
    if len(provenance) != 1:
        raise ValueError(
            "All LocationIndex objects in one manifest must originate from the "
            "same annotation set"
        )
    payload = {
        "schema_version": SCHEMA_VERSION,
        "normalized_sidecar_sha256": location_indices[0].normalized_annotation_sha256,
        "source_annotation_sha256": location_indices[0].annotation_sha256,
        "fusion": "token_embedding + scale * mean(subcellular_location_embeddings)",
        "fusion_scale": float(fusion_scale),
        "location_embedding_init_std": float(init_std),
        "missing_location_behavior": "zero vector",
        "modalities": [location_index.manifest() for location_index in location_indices],
    }
    return json.dumps(payload, indent=2, ensure_ascii=False) + "\n"
