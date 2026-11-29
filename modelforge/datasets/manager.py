"""Dataset importer, validator (encoding, empty, dedup, license, split leakage) & splitter."""

from __future__ import annotations

import csv
from collections import Counter
import hashlib
import io
import json
import random
import secrets
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Set

from modelforge.storage.artifacts import ArtifactStore
from modelforge.storage.database import StorageDatabase


@dataclass
class DatasetValidationReport:
    valid_utf8: bool
    raw_records: int
    empty_records_removed: int
    duplicate_records_removed: int
    clean_records: int
    total_chars: int
    license: str
    license_warning: str
    split_counts: Dict[str, int]
    split_leakage_count: int
    has_leakage: bool
    warnings: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _normalize_record(text: str) -> str:
    return " ".join(text.strip().lower().split())


class DatasetManager:
    """
    Specification Section 4 & 9:
    - Import TXT, Markdown, JSON, JSONL, CSV.
    - Validate encoding, empty entries, duplicates, license metadata, and train/val/test leakage.
    """

    def __init__(self, db: StorageDatabase, artifacts: ArtifactStore) -> None:
        self._db = db
        self._artifacts = artifacts

    @staticmethod
    def _parse_raw_bytes(raw: bytes, fmt: str) -> tuple[bool, List[str]]:
        fmt_low = fmt.lower().lstrip(".")
        if fmt_low == "pdf":
            return True, DatasetManager._parse_pdf(raw)
        try:
            text = raw.decode("utf-8")
            valid_utf8 = True
        except UnicodeDecodeError:
            text = raw.decode("utf-8", errors="replace")
            valid_utf8 = False

        fmt_low = fmt.lower().lstrip(".")
        if fmt_low in ("txt", "text"):
            blocks = [ln for ln in text.splitlines()]
            return valid_utf8, blocks
        if fmt_low in ("md", "markdown"):
            # Split Markdown by paragraphs / double newlines
            blocks = [blk.strip() for blk in text.split("\n\n")]
            return valid_utf8, blocks
        if fmt_low == "jsonl":
            records: List[str] = []
            for ln in text.splitlines():
                if not ln.strip():
                    continue
                obj = json.loads(ln)
                if isinstance(obj, str):
                    records.append(obj)
                elif isinstance(obj, dict):
                    val = obj.get("text") or obj.get("content") or obj.get("prompt") or json.dumps(obj, ensure_ascii=False)
                    if "completion" in obj or "response" in obj:
                        ans = obj.get("completion") or obj.get("response") or ""
                        val = f"{val}\n{ans}"
                    records.append(str(val))
            return valid_utf8, records
        if fmt_low == "json":
            parsed = json.loads(text)
            if isinstance(parsed, list):
                out = []
                for item in parsed:
                    if isinstance(item, str):
                        out.append(item)
                    elif isinstance(item, dict):
                        out.append(str(item.get("text") or item.get("content") or json.dumps(item, ensure_ascii=False)))
                return valid_utf8, out
            if isinstance(parsed, dict):
                items = parsed.get("records") or parsed.get("texts") or parsed.get("data") or [json.dumps(parsed, ensure_ascii=False)]
                return valid_utf8, [str(x.get("text", x) if isinstance(x, dict) else x) for x in items]
        if fmt_low == "csv":
            reader = csv.DictReader(io.StringIO(text))
            out_csv: List[str] = []
            for row in reader:
                val = row.get("text") or row.get("content") or " | ".join(f"{k}: {v}" for k, v in row.items() if v)
                out_csv.append(str(val))
            return valid_utf8, out_csv
        raise ValueError(f"Unsupported dataset format '{fmt}'. Supported: txt, md, json, jsonl, csv, pdf.")

    @staticmethod
    def _parse_pdf(raw: bytes) -> List[str]:
        """Extract bounded text from an explicitly supplied PDF; no OCR or network."""
        if not raw.startswith(b"%PDF-"):
            raise ValueError("Not a PDF file")
        if len(raw) > 10 * 1024 * 1024:
            raise ValueError("PDF exceeds the 10 MiB input limit")
        try:
            from pypdf import PdfReader
        except ImportError as exc:
            raise ValueError("PDF support requires pypdf; install modelforge-ai[pdf]") from exc
        try:
            reader = PdfReader(io.BytesIO(raw), strict=True)
            if reader.is_encrypted:
                raise ValueError("Encrypted PDFs are not supported")
            if len(reader.pages) > 100:
                raise ValueError("PDF exceeds the 100 page limit")
            records: List[str] = []
            characters = 0
            for page_number, page in enumerate(reader.pages, start=1):
                text = page.extract_text() or ""
                if not text.strip():
                    raise ValueError(f"PDF page {page_number} has no extractable text; OCR or page removal is required")
                characters += len(text)
                if characters > 2_000_000:
                    raise ValueError("PDF extracted text exceeds the 2 million character limit")
                # Split long pages into disjoint chunks, retaining page boundaries.
                for i in range(0, len(text), 2048):
                    part = text[i:i + 2048].strip()
                    if part:
                        records.append(part)
            if not records:
                raise ValueError("PDF has no extractable text; scanned PDFs require OCR")
            return records
        except ValueError:
            raise
        except Exception as exc:
            raise ValueError("PDF could not be parsed safely") from exc

    def ingest_dataset(
        self,
        project_id: str,
        name: str,
        raw_content: bytes | str,
        fmt: str = "txt",
        source_path: str = "inline",
        license_name: str = "unspecified",
        deduplicate: bool = True,
        split_ratios: tuple[float, float, float] = (0.8, 0.1, 0.1),
        seed: int = 42,
        tags: Optional[List[str]] = None,
        *,
        _fixed_splits: Optional[Dict[str, List[str]]] = None,
        _lineage: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        raw_bytes = raw_content.encode("utf-8") if isinstance(raw_content, str) else raw_content
        valid_utf8, raw_records = self._parse_raw_bytes(raw_bytes, fmt)

        non_empty: List[str] = []
        empty_removed = 0
        for r in raw_records:
            cleaned = r.strip()
            if not cleaned:
                empty_removed += 1
            else:
                non_empty.append(cleaned)

        deduped: List[str] = []
        seen_norm: Set[str] = set()
        dup_removed = 0
        for r in non_empty:
            norm = _normalize_record(r)
            if deduplicate and norm in seen_norm:
                dup_removed += 1
                continue
            seen_norm.add(norm)
            deduped.append(r)

        if not deduped:
            raise ValueError("Dataset contains 0 non-empty records after cleaning.")

        rng = random.Random(seed)
        shuffled = list(deduped)
        rng.shuffle(shuffled)

        n = len(shuffled)
        if n >= 3:
            n_train = max(1, int(round(n * split_ratios[0])))
            n_val = max(1, int(round(n * split_ratios[1])))
            if n_train + n_val >= n:
                n_train = max(1, n - 2)
                n_val = 1
            train_recs = shuffled[:n_train]
            val_recs = shuffled[n_train : n_train + n_val]
            test_recs = shuffled[n_train + n_val :]
        elif n == 2:
            train_recs, val_recs, test_recs = [shuffled[0]], [shuffled[1]], []
        else:
            train_recs, val_recs, test_recs = shuffled, [], []

        if _fixed_splits is not None:
            self.validate_training_splits(_fixed_splits)
            fixed_records = [record for key in ("train", "val", "test") for record in _fixed_splits[key]]
            if Counter(fixed_records) != Counter(deduped):
                raise ValueError("Fixed split records do not match dataset content")
            train_recs, val_recs, test_recs = (list(_fixed_splits[key]) for key in ("train", "val", "test"))

        # Check leakage across splits using normalized record fingerprints
        train_set = {_normalize_record(x) for x in train_recs}
        val_set = {_normalize_record(x) for x in val_recs}
        test_set = {_normalize_record(x) for x in test_recs}
        leakage = len(train_set & val_set) + len(train_set & test_set) + len(val_set & test_set)

        warnings: List[str] = []
        if not valid_utf8:
            warnings.append("Input contained invalid UTF-8 sequences that were replaced.")
        lic_warn = ""
        if license_name.strip().lower() in ("", "unspecified", "unknown"):
            lic_warn = "Dataset license is unspecified; verify redistribution rights before publishing."
            warnings.append(lic_warn)
        if leakage > 0:
            warnings.append(f"Detected {leakage} overlapping normalized records across splits.")

        report = DatasetValidationReport(
            valid_utf8=valid_utf8,
            raw_records=len(raw_records),
            empty_records_removed=empty_removed,
            duplicate_records_removed=dup_removed,
            clean_records=len(deduped),
            total_chars=sum(len(x) for x in deduped),
            license=license_name,
            license_warning=lic_warn,
            split_counts={"train": len(train_recs), "val": len(val_recs), "test": len(test_recs)},
            split_leakage_count=leakage,
            has_leakage=leakage > 0,
            warnings=warnings,
        )

        ds_id = f"ds-{secrets.token_hex(5)}"
        stored_dir = self._artifacts.datasets_dir / ds_id
        stored_dir.mkdir(parents=True, exist_ok=True)
        stored_jsonl = stored_dir / "clean_dataset.jsonl"
        payload_lines = [json.dumps({"text": r}, ensure_ascii=False) for r in deduped]
        stored_bytes = ("\n".join(payload_lines) + "\n").encode("utf-8")
        stored_jsonl.write_bytes(stored_bytes)
        sha = hashlib.sha256(stored_bytes).hexdigest()

        splits_payload = {"train": train_recs, "val": val_recs, "test": test_recs}
        split_bytes = (json.dumps(splits_payload, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
        (stored_dir / "splits.json").write_bytes(split_bytes)

        now = time.time()
        provenance = {
            "schema_version": 1, "source": source_path, "license": license_name,
            "source_sha256": hashlib.sha256(raw_bytes).hexdigest(),
            "clean_sha256": sha, "split_sha256": hashlib.sha256(split_bytes).hexdigest(),
            "seed": seed, "split_ratios": list(split_ratios), "deduplicate": deduplicate,
            "format": fmt.lower().lstrip("."), "created_at": now,
            "transformations": ["parse", "strip", "remove_empty", "deduplicate_normalized" if deduplicate else "retain_duplicates", "seeded_record_split"],
            "note": "Unsigned provenance; hashes detect accidental changes, not malicious changes to the manifest.",
        }
        if fmt.lower().lstrip(".") == "pdf":
            provenance["transformations"] = ["pdf_text_extraction", "disjoint_page_chunks_2048_chars", "strip", "remove_empty", "deduplicate_normalized" if deduplicate else "retain_duplicates", "seeded_record_split"]
        if _lineage is not None:
            provenance["lineage"] = _lineage
            provenance["transformations"] = ["preserve_parent_splits", "append_new_train_records"]
            provenance["split_ratios"] = None
            provenance["seed"] = None
        provenance_bytes = (json.dumps(provenance, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
        (stored_dir / "provenance.json").write_bytes(provenance_bytes)
        validation = report.to_dict()
        validation["provenance_sha256"] = hashlib.sha256(provenance_bytes).hexdigest()
        record = {
            "id": ds_id,
            "project_id": project_id,
            "name": name,
            "format": fmt.lower().lstrip("."),
            "source_path": source_path,
            "stored_path": str(stored_jsonl),
            "sha256": sha,
            "license": license_name,
            "record_count": len(deduped),
            "validation": validation,
            "splits": {"train": len(train_recs), "val": len(val_recs), "test": len(test_recs)},
            "tags": tags or [],
            "created_at": now,
            "provenance": provenance,
        }
        self._db.upsert_row(
            "datasets",
            {
                "id": ds_id,
                "project_id": project_id,
                "name": name,
                "format": record["format"],
                "source_path": source_path,
                "stored_path": str(stored_jsonl),
                "sha256": sha,
                "license": license_name,
                "record_count": len(deduped),
                "validation_json": json.dumps(validation, ensure_ascii=False),
                "splits_json": json.dumps(record["splits"], ensure_ascii=False),
                "tags_json": json.dumps(tags or [], ensure_ascii=False),
                "created_at": now,
            },
        )
        return record

    def ingest_file(
        self,
        project_id: str,
        file_path: Path,
        name: Optional[str] = None,
        license_name: str = "unspecified",
        seed: int = 42,
    ) -> Dict[str, Any]:
        fmt = file_path.suffix.lstrip(".") or "txt"
        return self.ingest_dataset(
            project_id=project_id,
            name=name or file_path.stem,
            raw_content=file_path.read_bytes(),
            fmt=fmt,
            source_path=str(file_path),
            license_name=license_name,
            seed=seed,
        )

    def append_training_version(
        self, parent_id: str, raw_content: bytes | str, *, fmt: str = "txt",
        name: Optional[str] = None, source: str = "inline", license_name: str = "unspecified",
        rights_confirmed: bool = False,
    ) -> Dict[str, Any]:
        """Create a branched dataset snapshot; hold out parent validation and test unchanged."""
        if rights_confirmed is not True:
            raise ValueError("Confirm rights to use the appended data")
        parent = self.get_dataset(parent_id)
        splits = self.load_splits(parent_id)
        self.validate_training_splits(splits)
        split_file = Path(parent["stored_path"]).parent / "splits.json"
        split_bytes = split_file.read_bytes()
        split_sha = hashlib.sha256(split_bytes).hexdigest()
        manifest = parent.get("provenance")
        if (manifest and manifest.get("split_sha256") != split_sha) or json.loads(split_bytes) != splits:
            raise ValueError("Parent split changed during snapshot")
        clean_bytes = Path(parent["stored_path"]).read_bytes()
        if hashlib.sha256(clean_bytes).hexdigest() != parent["sha256"]:
            raise ValueError("Parent content integrity check failed")
        parent_records = [json.loads(line)["text"] for line in clean_bytes.splitlines() if line.strip()]
        if Counter(parent_records) != Counter(record for key in ("train", "val", "test") for record in splits[key]):
            raise ValueError("Parent split records do not match parent content")
        delta = raw_content.encode("utf-8") if isinstance(raw_content, str) else raw_content
        valid_utf8, parsed = self._parse_raw_bytes(delta, fmt)
        if not valid_utf8:
            raise ValueError("Appended data must be valid UTF-8")
        additions = [record.strip() for record in parsed if record.strip()]
        if not additions:
            raise ValueError("Appended data contains no records")
        existing = {_normalize_record(record) for record in parent_records}
        for record in additions:
            normalized = _normalize_record(record)
            if normalized in existing:
                raise ValueError("Appended data duplicates a parent or appended record")
            existing.add(normalized)
        merged = parent_records + additions
        raw = ("\n".join(json.dumps({"text": item}, ensure_ascii=False) for item in merged) + "\n").encode("utf-8")
        fixed = {"train": splits["train"] + additions, "val": splits["val"], "test": splits["test"]}
        lineage = {
            "parent_id": parent_id, "parent_clean_sha256": parent["sha256"],
            "parent_split_sha256": split_sha, "parent_manifest_verified": bool(manifest is not None and parent["validation"].get("provenance_sha256")),
            "parent_license": parent["license"], "addition_source": source,
            "addition_format": fmt.lower().lstrip("."), "addition_license": license_name,
            "addition_sha256": hashlib.sha256(delta).hexdigest(), "addition_count": len(additions),
            "rights_confirmed_by_user": True,
        }
        return self.ingest_dataset(parent["project_id"], name or parent["name"], raw, fmt="jsonl",
            source_path="derived from " + parent_id, license_name="unspecified", deduplicate=False,
            tags=parent["tags"], _fixed_splits=fixed, _lineage=lineage)

    def version_lineage(self, dataset_id: str) -> List[Dict[str, Any]]:
        """Return selected version followed by its ancestors, without guessing legacy history."""
        result: List[Dict[str, Any]] = []
        seen: Set[str] = set()
        while dataset_id:
            if dataset_id in seen or len(result) >= 1000:
                raise ValueError("Invalid or excessively long dataset lineage")
            seen.add(dataset_id)
            ds = self.get_dataset(dataset_id)
            self.load_splits(dataset_id)
            if hashlib.sha256(Path(ds["stored_path"]).read_bytes()).hexdigest() != ds["sha256"]:
                raise ValueError("Dataset content integrity check failed")
            result.append(ds)
            lineage = (ds.get("provenance") or {}).get("lineage") or {}
            parent_id = lineage.get("parent_id")
            if parent_id:
                parent = self.get_dataset(parent_id)
                parent_splits = Path(parent["stored_path"]).parent / "splits.json"
                if (parent["project_id"] != ds["project_id"] or
                    parent["sha256"] != lineage.get("parent_clean_sha256") or
                    hashlib.sha256(parent_splits.read_bytes()).hexdigest() != lineage.get("parent_split_sha256")):
                    raise ValueError("Parent version integrity check failed")
            dataset_id = parent_id
        return result

    @staticmethod
    def _load_provenance(stored_path: str) -> Optional[Dict[str, Any]]:
        path = Path(stored_path).parent / "provenance.json"
        if not path.exists():
            return None  # Legacy datasets remain readable; original provenance is unknown.
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(data, dict) or data.get("schema_version") != 1:
                raise ValueError("Unsupported dataset provenance")
            return data
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError("Dataset provenance is unreadable") from exc

    def get_dataset(self, dataset_id: str) -> Dict[str, Any]:
        row = self._db.query_one("SELECT * FROM datasets WHERE id = ?", (dataset_id,))
        if not row:
            raise KeyError(f"Dataset not found: {dataset_id}")
        validation = json.loads(row["validation_json"] or "{}")
        provenance = self._load_provenance(row["stored_path"])
        expected = validation.get("provenance_sha256")
        if expected:
            path = Path(row["stored_path"]).parent / "provenance.json"
            if provenance is None or hashlib.sha256(path.read_bytes()).hexdigest() != expected:
                raise ValueError("Dataset provenance integrity check failed")
        return {
            "id": row["id"],
            "project_id": row["project_id"],
            "name": row["name"],
            "format": row["format"],
            "source_path": row["source_path"],
            "stored_path": row["stored_path"],
            "sha256": row["sha256"],
            "license": row["license"],
            "record_count": row["record_count"],
            "validation": validation,
            "splits": json.loads(row["splits_json"] or "{}"),
            "tags": json.loads(row["tags_json"] or "[]"),
            "created_at": row["created_at"],
            "provenance": provenance,
        }

    @staticmethod
    def validate_training_splits(splits: Dict[str, List[str]]) -> None:
        """Fail closed for missing validation or normalized cross-split leakage."""
        for name in ("train", "val", "test"):
            if not isinstance(splits.get(name), list) or any(not isinstance(x, str) or not x.strip() for x in splits[name]):
                raise ValueError(f"Invalid {name} split")
        if not splits["train"] or not splits["val"]:
            raise ValueError("Training requires separate nonempty train and validation splits")
        sets = [{_normalize_record(x) for x in splits[name]} for name in ("train", "val", "test")]
        if sets[0] & sets[1] or sets[0] & sets[2] or sets[1] & sets[2]:
            raise ValueError("Dataset contains normalized records shared across splits")

    def load_splits(self, dataset_id: str) -> Dict[str, List[str]]:
        ds = self.get_dataset(dataset_id)
        splits_file = Path(ds["stored_path"]).parent / "splits.json"
        split_bytes = splits_file.read_bytes()
        provenance = ds["provenance"]
        if provenance is not None:
            actual = hashlib.sha256(split_bytes).hexdigest()
            if actual != provenance.get("split_sha256"):
                raise ValueError("Dataset split integrity check failed; refusing to use altered splits")
            clean_hash = hashlib.sha256(Path(ds["stored_path"]).read_bytes()).hexdigest()
            if clean_hash != provenance.get("clean_sha256") or clean_hash != ds["sha256"]:
                raise ValueError("Dataset content integrity check failed; refusing to use altered data")
        return json.loads(split_bytes)

    def list_datasets(self, project_id: str = "") -> List[Dict[str, Any]]:
        if project_id:
            rows = self._db.query_all(
                "SELECT id FROM datasets WHERE project_id = ? ORDER BY created_at DESC",
                (project_id,),
            )
        else:
            rows = self._db.query_all("SELECT id FROM datasets ORDER BY created_at DESC")
        return [self.get_dataset(r["id"]) for r in rows]
