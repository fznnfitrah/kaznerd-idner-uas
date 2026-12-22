#!/usr/bin/env python3
"""Konversi anotasi token-level PN Surabaya menjadi format KazNERD (CoNLL/IOB2).

Sumber utama:
    PN-Sby-230411100145-fulltext-token.csv
    kolom: doc_id,file_sumber,baris_ke,token_ke,token,tag_iob

Output:
    <output-dir>/IOB2_train.txt
    <output-dir>/IOB2_valid.txt
    <output-dir>/IOB2_test.txt
    <output-dir>/with_sentID/IOB2_train2.txt
    <output-dir>/with_sentID/IOB2_valid2.txt
    <output-dir>/with_sentID/IOB2_test2.txt
    <output-dir>/labels.txt
    <output-dir>/stats.json
    <output-dir>/Readme.md

Format mengikuti KazNERD:
    token<TAB/SPASI>LABEL
    baris kosong sebagai pemisah kalimat
    label O / B-<TIPE> / I-<TIPE>

Catatan:
- Tag sumber memakai underscore (B_VERN); skrip menormalkan menjadi B-VERN.
- Segmentasi dilakukan ulang agar tidak memotong entitas dan tidak memecah
  singkatan seperti Sdr., Rp., PT., No., atau nomor urut 1., 2.
- Header/footer halaman dapat dibuang agar nomor putusan tidak mendominasi.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import re
import shlex
import statistics
import sys
import tempfile
from collections import Counter, defaultdict
from pathlib import Path


ENTITY_TYPES = [
    "ADVO",
    "ARTV",
    "CRIA",
    "DEFN",
    "JUDG",
    "JUDP",
    "PENA",
    "PROS",
    "PUNI",
    "REGI",
    "TIMV",
    "VERN",
]
LABELS = ["O"] + [
    f"{prefix}-{entity}"
    for entity in ENTITY_TYPES
    for prefix in ("B", "I")
]
LABEL_SET = set(LABELS)

# Singkatan yang umum muncul di putusan. Jangan memecah kalimat setelah token ini.
ABBREVIATIONS = {
    "sdr.",
    "sdri.",
    "rp.",
    "cv.",
    "pt.",
    "an.",
    "no.",
    "jl.",
    "ji.",
    "kg.",
    "kec.",
    "kel.",
    "hal.",
    "h.",
    "m.h.",
    "s.h.",
    "m.",
    "dr.",
    "prof.",
    "hj.",
    "hjh.",
    "kh.",
    "ust.",
    "dll.",
    "dsb.",
    "dst.",
    "tbk.",
    "persero.",
    "a.n.",
    "u.b.",
    "s.d.",
    "moch.",
    "nopol.",
    "rw.",
    "rt.",
    "a.",
    "i.",
    "ii.",
    "iii.",
    "iv.",
    "v.",
    "vi.",
    "vii.",
    "viii.",
    "ix.",
    "x.",
    "per.",
    "tgl.",
    "th.",
    "thn.",
    "jo.",
    "jp.",
    "kuhp.",
    "kuhap.",
}

FOOTER_RE = re.compile(r"(?i)^\s*(?:halaman|hal\.?)\s*\d+")
LOWERCASE_RE = re.compile(r"^[a-z]")
TRAILING_PUNCT = "\"'”’»)]}"


def normalize_tag(raw: str) -> str:
    """Ubah B_VERN -> B-VERN; O tetap O."""
    raw = raw.strip()
    if raw == "O":
        return raw
    if raw.startswith(("B_", "I_")):
        tag = raw.replace("_", "-", 1)
        if tag not in LABEL_SET:
            raise ValueError(f"Tag tidak dikenal: {raw!r}")
        return tag
    if raw in LABEL_SET:
        return raw
    raise ValueError(f"Tag tidak dikenal: {raw!r}")


def core_token(token: str) -> str:
    """Buang tanda kutip/tutup kurung di akhir token untuk cek tanda baca."""
    return token.rstrip(TRAILING_PUNCT)


def is_abbreviation(token: str) -> bool:
    token = core_token(token)
    low = token.lower()
    if not token:
        return False
    if low in ABBREVIATIONS:
        return True
    if re.fullmatch(r"[A-Z]\.(?:[A-Z]\.)+", token):
        return True
    if re.fullmatch(r"[IVXLC]+\.", token):
        return True
    if re.fullmatch(r"\d+\.", token):
        return True
    if re.fullmatch(r"[A-Za-z]{1,3}\.", token):
        return True
    # Singkatan huruf besar pendek: MOCH., PT., CV.
    if token.endswith(".") and 2 <= len(token) <= 6 and token[-2].isupper():
        return True
    return False


def ends_sentence(token: str) -> bool:
    return core_token(token).endswith((".", "?", "!"))


def is_footer_line(text: str) -> bool:
    return bool(FOOTER_RE.match(text))


def segment_document(
    tokens: list[str],
    tags: list[str],
    max_tokens: int,
) -> list[tuple[list[str], list[str]]]:
    """Pecah token dokumen menjadi kalimat yang aman untuk IOB2.

    Aturan:
    - Pecah setelah . ? ! (bukan : atau ;).
    - Jangan pecah setelah singkatan atau nomor urut.
    - Jangan pecah jika token berikutnya masih I- (di dalam entitas).
    - Jangan pecah jika token berikutnya diawali huruf kecil.
    - Jika max_tokens tercapai, paksa pecah hanya bila tidak di dalam entitas.
    """
    sentences: list[tuple[list[str], list[str]]] = []
    buf_tokens: list[str] = []
    buf_tags: list[str] = []
    n = len(tokens)

    for i, (token, tag) in enumerate(zip(tokens, tags)):
        buf_tokens.append(token)
        buf_tags.append(tag)

        if i == n - 1:
            break

        next_token = tokens[i + 1]
        next_tag = tags[i + 1]
        inside_entity = next_tag.startswith("I-")

        boundary = False
        if ends_sentence(token) and not inside_entity and not is_abbreviation(token):
            next_core = next_token.lstrip("\"'“‘«([{")
            if not LOWERCASE_RE.match(next_core):
                boundary = True

        if max_tokens and len(buf_tokens) >= max_tokens and not inside_entity:
            boundary = True

        if boundary:
            sentences.append((buf_tokens, buf_tags))
            buf_tokens, buf_tags = [], []

    if buf_tokens:
        sentences.append((buf_tokens, buf_tags))
    return sentences


def fix_iob2(tokens: list[str], tags: list[str]) -> tuple[list[str], Counter]:
    """Perbaiki pelanggaran IOB2 tanpa mengubah token.

    - I-X di awal kalimat -> B-X.
    - I-X tanpa B-X/I-X sebelumnya -> B-X.
    """
    fixed = Counter()
    result = list(tags)
    for i, tag in enumerate(result):
        if not tag.startswith("I-"):
            continue
        base = "B-" + tag[2:]
        if i == 0:
            result[i] = base
            fixed[tag] += 1
            continue
        prev = result[i - 1]
        if prev not in (tag, base):
            result[i] = base
            fixed[tag] += 1
    return result, fixed


def read_source_documents(
    token_csv: Path,
    drop_footer: bool,
    stats: dict,
):
    """Yield (doc_id, tokens, tags) per dokumen, sudah tanpa footer.

    CSV harus terurut per doc_id, baris_ke, token_ke.
    """
    seen_docs: set[str] = set()
    current_doc: str | None = None
    current_line: str | None = None
    doc_tokens: list[str] = []
    doc_tags: list[str] = []
    line_tokens: list[str] = []
    line_tags: list[str] = []

    def flush_line() -> None:
        nonlocal line_tokens, line_tags
        if not line_tokens:
            return
        text = " ".join(line_tokens)
        if drop_footer and is_footer_line(text):
            stats["footer_lines"] += 1
            stats["footer_tokens"] += len(line_tokens)
            stats["footer_tag_counts"].update(line_tags)
        else:
            doc_tokens.extend(line_tokens)
            doc_tags.extend(line_tags)
        line_tokens, line_tags = [], []

    with token_csv.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        required = {"doc_id", "baris_ke", "token_ke", "token", "tag_iob"}
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"Kolom wajib tidak ditemukan: {sorted(missing)}")

        for row in reader:
            stats["source_rows"] += 1
            doc = row["doc_id"]
            line = row["baris_ke"]
            token = row["token"]
            raw_tag = row["tag_iob"]

            if not token or any(ch.isspace() for ch in token):
                raise ValueError(f"Token tidak valid di {doc} baris {line}: {token!r}")

            tag = normalize_tag(raw_tag)
            stats["source_tag_counts"][tag] += 1
            stats["source_tokens"] += 1

            if current_doc is None:
                current_doc = doc
                current_line = line
            elif doc != current_doc:
                flush_line()
                if doc_tokens:
                    yield current_doc, doc_tokens, doc_tags
                if doc in seen_docs:
                    raise ValueError(f"doc_id muncul tidak berurutan: {doc!r}")
                seen_docs.add(current_doc)
                current_doc = doc
                current_line = line
                doc_tokens, doc_tags = [], []
            elif line != current_line:
                flush_line()
                current_line = line

            line_tokens.append(token)
            line_tags.append(tag)

    flush_line()
    if current_doc is not None:
        if doc_tokens:
            yield current_doc, doc_tokens, doc_tags
        seen_docs.add(current_doc)

    stats["source_docs"] = len(seen_docs)


def process_source(
    token_csv: Path,
    temp_path: Path,
    max_tokens: int,
    drop_footer: bool,
    stats: dict,
) -> dict[str, int]:
    """Segmentasi semua dokumen dan tulis kalimat ke temp JSONL."""
    doc_sentence_counts: dict[str, int] = {}
    total_docs = 0

    with temp_path.open("w", encoding="utf-8", newline="\n") as out:
        for doc_id, tokens, tags in read_source_documents(
            token_csv, drop_footer, stats
        ):
            total_docs += 1
            sentences = segment_document(tokens, tags, max_tokens)
            if not sentences:
                continue

            kept = 0
            for sent_tokens, sent_tags in sentences:
                if not sent_tokens:
                    continue
                sent_tags, fixed = fix_iob2(sent_tokens, sent_tags)
                if fixed:
                    stats["iob2_fixes"].update(fixed)

                record = {
                    "doc_id": doc_id,
                    "tokens": sent_tokens,
                    "tags": sent_tags,
                }
                out.write(json.dumps(record, ensure_ascii=False))
                out.write("\n")

                kept += 1
                stats["output_sentences"] += 1
                stats["output_tokens"] += len(sent_tokens)
                stats["output_tag_counts"].update(sent_tags)
                stats["sentence_lengths"].append(len(sent_tokens))

            if kept:
                doc_sentence_counts[doc_id] = kept
            if total_docs % 25 == 0:
                print(f"  ... {total_docs} dokumen diproses", flush=True)

    stats["processed_docs"] = total_docs
    return doc_sentence_counts


def assign_splits(
    doc_sentence_counts: dict[str, int],
    ratios: list[float],
    seed: int,
) -> tuple[dict[str, str], dict[str, list[str]]]:
    """Bagi dokumen ke train/valid/test berdasarkan jumlah kalimat.

    Semua kalimat satu dokumen masuk split yang sama.
    """
    if len(ratios) != 3 or abs(sum(ratios) - 1.0) > 1e-6:
        raise ValueError("--ratios harus tiga angka dan berjumlah 1.0")

    split_names = ["train", "valid", "test"]
    total = sum(doc_sentence_counts.values())
    if total == 0:
        raise ValueError("Tidak ada kalimat yang bisa dibagi")

    targets = [total * r for r in ratios]
    current = [0.0, 0.0, 0.0]
    split_of: dict[str, str] = {}
    docs_by_split: dict[str, list[str]] = {name: [] for name in split_names}

    doc_ids = list(doc_sentence_counts)
    rng = random.Random(seed)
    rng.shuffle(doc_ids)
    # Stable sort: dokumen besar dialokasikan lebih dulu, tie-break acak.
    doc_ids.sort(key=lambda d: doc_sentence_counts[d], reverse=True)

    for doc_id in doc_ids:
        count = doc_sentence_counts[doc_id]
        idx = max(range(3), key=lambda i: targets[i] - current[i])
        split_of[doc_id] = split_names[idx]
        docs_by_split[split_names[idx]].append(doc_id)
        current[idx] += count

    # Jangan biarkan split dengan rasio > 0 menjadi kosong.
    empty = [
        name
        for idx, name in enumerate(split_names)
        if not docs_by_split[name] and ratios[idx] > 0
    ]
    if empty and len(doc_ids) >= 3:
        for name in empty:
            donor = max(split_names, key=lambda s: len(docs_by_split[s]))
            moved = docs_by_split[donor].pop()
            docs_by_split[name].append(moved)
            split_of[moved] = name

    # Pastikan tidak ada dokumen di lebih dari satu split.
    all_docs = [d for docs in docs_by_split.values() for d in docs]
    if len(all_docs) != len(set(all_docs)):
        raise RuntimeError("Kebocoran dokumen antar-split terdeteksi")

    return split_of, docs_by_split


def assign_sentence_splits(
    temp_path: Path,
    ratios: list[float],
    seed: int,
) -> list[tuple[int, dict]]:
    """Alternatif: acak level kalimat, bukan level dokumen.

    Mengembalikan daftar (split_index, record) untuk ditulis.
    """
    records: list[dict] = []
    with temp_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            records.append(json.loads(line))

    rng = random.Random(seed)
    rng.shuffle(records)
    total = len(records)
    n_train = int(total * ratios[0])
    n_valid = int(total * ratios[1])
    result: list[tuple[int, dict]] = []
    for i, rec in enumerate(records):
        if i < n_train:
            split = 0
        elif i < n_train + n_valid:
            split = 1
        else:
            split = 2
        result.append((split, rec))
    return result


def write_outputs(
    temp_path: Path,
    output_dir: Path,
    split_of: dict[str, str],
    split_by: str,
    ratios: list[float],
    seed: int,
    stats: dict,
) -> None:
    """Tulis file IOB2 dan varian with_sentID."""
    split_names = ["train", "valid", "test"]
    output_dir.mkdir(parents=True, exist_ok=True)
    sentid_dir = output_dir / "with_sentID"
    sentid_dir.mkdir(exist_ok=True)

    files = {
        name: (output_dir / f"IOB2_{name}.txt").open(
            "w", encoding="utf-8", newline="\n"
        )
        for name in split_names
    }
    id_files = {
        name: (sentid_dir / f"IOB2_{name}2.txt").open(
            "w", encoding="utf-8", newline="\n"
        )
        for name in split_names
    }

    split_stats = {
        name: {
            "doc_ids": set(),
            "sentences": 0,
            "tokens": 0,
            "tag_counts": Counter(),
        }
        for name in split_names
    }
    id_counter = 1

    def write_sentence(
        name: str,
        tokens: list[str],
        tags: list[str],
        sentence_id: int,
    ) -> None:
        fh = files[name]
        for token, tag in zip(tokens, tags):
            fh.write(f"{token} {tag}\n")
        fh.write("\n")

        id_fh = id_files[name]
        id_fh.write(f"AID{sentence_id:06d} O\n")
        for token, tag in zip(tokens, tags):
            id_fh.write(f"{token} {tag}\n")
        id_fh.write("\n")

    try:
        if split_by == "doc":
            with temp_path.open("r", encoding="utf-8") as handle:
                for line in handle:
                    rec = json.loads(line)
                    name = split_of[rec["doc_id"]]
                    tokens = rec["tokens"]
                    tags = rec["tags"]
                    write_sentence(name, tokens, tags, id_counter)
                    id_counter += 1
                    split_stats[name]["doc_ids"].add(rec["doc_id"])
                    split_stats[name]["sentences"] += 1
                    split_stats[name]["tokens"] += len(tokens)
                    split_stats[name]["tag_counts"].update(tags)
        else:
            for split_idx, rec in assign_sentence_splits(temp_path, ratios, seed):
                name = split_names[split_idx]
                tokens = rec["tokens"]
                tags = rec["tags"]
                write_sentence(name, tokens, tags, id_counter)
                id_counter += 1
                split_stats[name]["doc_ids"].add(rec["doc_id"])
                split_stats[name]["sentences"] += 1
                split_stats[name]["tokens"] += len(tokens)
                split_stats[name]["tag_counts"].update(tags)
    finally:
        for fh in files.values():
            fh.close()
        for fh in id_files.values():
            fh.close()

    for name in split_names:
        docs = sorted(split_stats[name]["doc_ids"])
        stats["splits"][name] = {
            "docs": len(docs),
            "sentences": split_stats[name]["sentences"],
            "tokens": split_stats[name]["tokens"],
            "tag_counts": dict(
                sorted(split_stats[name]["tag_counts"].items())
            ),
            "doc_ids": docs,
        }


def write_labels(output_dir: Path) -> None:
    with (output_dir / "labels.txt").open("w", encoding="utf-8", newline="\n") as fh:
        for label in LABELS:
            fh.write(label + "\n")


def write_readme(output_dir: Path, stats: dict) -> None:
    length = stats.get("sentence_length", {})
    at_cap = length.get("at_max_tokens", 0)
    count = length.get("count", 0)
    cap_pct = (at_cap / count * 100) if count else 0.0
    lines = [
        "# Dataset NER Putusan PN Surabaya (format KazNERD)",
        "",
        "Dataset ini dikonversi dari anotasi token-level "
        "`PN-Sby-230411100145-fulltext-token.csv`.",
        "",
        "## Sumber dan cara membuat ulang",
        "",
        f"- Sumber: `{stats.get('source', '-')}`",
        f"- Perintah: `{stats.get('command', '-')}`",
        f"- Split: `{stats['split_by']}` | seed `{stats['seed']}` | "
        f"rasio `{stats['ratios']}`",
        f"- Batas token per kalimat: `{stats['max_tokens']}` (0 = tanpa batas)",
        f"- Footer halaman dibuang: `{stats['drop_footer']}` "
        f"({stats['footer_lines']:,} baris, {stats['footer_tokens']:,} token)",
        "",
        "## Format",
        "",
        "- Satu baris: `token LABEL`",
        "- Baris kosong memisahkan kalimat.",
        "- Label memakai skema IOB2: `O`, `B-<TIPE>`, `I-<TIPE>`.",
        "- Varian `with_sentID/` menambahkan baris `AID<nomor> O` di awal setiap kalimat.",
        "",
        "## Statistik",
        "",
        f"- Sumber token: {stats['source_tokens']:,}",
        f"- Footer dibuang: {stats['footer_tokens']:,} token",
        f"- Token output: {stats['output_tokens']:,}",
        f"- Kalimat output: {stats['output_sentences']:,}",
        f"- Dokumen: {stats['processed_docs']}",
        "",
        "| Split | Dokumen | Kalimat | Token |",
        "|---|---:|---:|---:|",
    ]
    for name in ("train", "valid", "test"):
        s = stats["splits"][name]
        lines.append(
            f"| {name} | {s['docs']} | {s['sentences']:,} | {s['tokens']:,} |"
        )
    lines += [
        "",
        "## Panjang kalimat",
        "",
        "| Metrik | Nilai |",
        "|---|---:|",
        f"| Minimum | {length.get('min', 0):,} |",
        f"| Median | {length.get('median', 0):,} |",
        f"| Rata-rata | {length.get('mean', 0):,} |",
        f"| Maksimum | {length.get('max', 0):,} |",
        f"| Mencapai batas max_tokens | {at_cap:,} ({cap_pct:.1f}%) |",
        "",
        "## Label",
        "",
        "```",
        "\n".join(LABELS),
        "```",
        "",
        "## Catatan kualitas data",
        "",
        "- Anotasi berasal dari aturan (rule-based), bukan anotasi manual penuh.",
        "- Segmentasi dilakukan ulang agar tidak memotong entitas dan singkatan.",
        "- Split dilakukan per dokumen agar tidak ada kebocoran dokumen antar-split.",
        "- Kalimat yang 'mencapai batas max_tokens' adalah potongan paksa, "
        "bukan batas kalimat alami. Naikkan `--max-tokens` bila ingin konteks "
        "lebih panjang.",
        "- Distribusi label sangat tidak seimbang; kelas langka (mis. `ADVO`) "
        "hanya puluhan token dan sulit dipelajari model.",
        "- Kode KazNERD (`bert/kaznerd.py`, `run_predict_kaznerd.py`) masih "
        "meng-hardcode 51 label KazNERD. Sesuaikan dengan `labels.txt` "
        "(25 label) sebelum training.",
        "",
    ]
    (output_dir / "Readme.md").write_text("\n".join(lines), encoding="utf-8")


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Konversi CSV token-level PN Surabaya ke format KazNERD IOB2."
    )
    parser.add_argument(
        "--token-csv",
        type=Path,
        required=True,
        help="Path PN-Sby-...-fulltext-token.csv",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("ID_NER"),
        help="Folder output (default: ID_NER)",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--ratios",
        type=float,
        nargs=3,
        default=[0.8, 0.1, 0.1],
        metavar=("TRAIN", "VALID", "TEST"),
        help="Rasio split (default: 0.8 0.1 0.1)",
    )
    parser.add_argument(
        "--split-by",
        choices=["doc", "sentence"],
        default="doc",
        help="Level split (default: doc)",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=128,
        help="Batas maksimum token per kalimat (default: 128)",
    )
    parser.add_argument(
        "--drop-footer",
        dest="drop_footer",
        action="store_true",
        default=True,
        help="Buang baris header/footer halaman (default: aktif)",
    )
    parser.add_argument(
        "--keep-footer",
        dest="drop_footer",
        action="store_false",
        help="Pertahankan header/footer halaman",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Hitung dan validasi tanpa menulis file final",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Timpa output yang sudah ada",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)

    if not args.token_csv.is_file():
        print(f"[X] Sumber tidak ditemukan: {args.token_csv}", file=sys.stderr)
        return 2

    if (
        len(args.ratios) != 3
        or any(r < 0 for r in args.ratios)
        or abs(sum(args.ratios) - 1.0) > 1e-6
    ):
        print(
            "[X] --ratios harus tiga angka non-negatif dan berjumlah 1.0",
            file=sys.stderr,
        )
        return 2

    if args.max_tokens < 0:
        print("[X] --max-tokens tidak boleh negatif", file=sys.stderr)
        return 2

    output_dir = args.output_dir
    final_files = [
        output_dir / "IOB2_train.txt",
        output_dir / "IOB2_valid.txt",
        output_dir / "IOB2_test.txt",
    ]
    if not args.dry_run:
        if output_dir.exists() and any(path.exists() for path in final_files):
            if not args.force:
                print(
                    f"[X] Output sudah ada di {output_dir}. Gunakan --force untuk menimpa.",
                    file=sys.stderr,
                )
                return 2
        output_dir.mkdir(parents=True, exist_ok=True)

    stats: dict = {
        "source": str(args.token_csv),
        "command": shlex.join(sys.argv),
        "source_rows": 0,
        "source_docs": 0,
        "source_tokens": 0,
        "source_tag_counts": Counter(),
        "footer_lines": 0,
        "footer_tokens": 0,
        "footer_tag_counts": Counter(),
        "processed_docs": 0,
        "output_sentences": 0,
        "output_tokens": 0,
        "output_tag_counts": Counter(),
        "iob2_fixes": Counter(),
        "sentence_lengths": [],
        "seed": args.seed,
        "ratios": args.ratios,
        "split_by": args.split_by,
        "max_tokens": args.max_tokens,
        "drop_footer": args.drop_footer,
        "splits": {},
    }

    temp_file = tempfile.NamedTemporaryFile(
        prefix="kaznerd_sentences_",
        suffix=".jsonl",
        delete=False,
    )
    temp_path = Path(temp_file.name)
    temp_file.close()

    try:
        print(f"[i] Membaca {args.token_csv}")
        print(f"[i] drop_footer={args.drop_footer} max_tokens={args.max_tokens}")
        doc_sentence_counts = process_source(
            token_csv=args.token_csv,
            temp_path=temp_path,
            max_tokens=args.max_tokens,
            drop_footer=args.drop_footer,
            stats=stats,
        )

        if not doc_sentence_counts:
            print("[X] Tidak ada kalimat yang dihasilkan.", file=sys.stderr)
            return 1

        print(f"[i] Kalimat: {stats['output_sentences']:,}")
        print(f"[i] Token output: {stats['output_tokens']:,}")
        print(f"[i] Footer dibuang: {stats['footer_tokens']:,} token")
        print(f"[i] Total token sumber: {stats['source_tokens']:,}")

        expected = stats["output_tokens"] + stats["footer_tokens"]
        if expected != stats["source_tokens"]:
            print(
                "[X] Jumlah token tidak konsisten: "
                f"{stats['output_tokens']:,} + {stats['footer_tokens']:,} "
                f"!= {stats['source_tokens']:,}",
                file=sys.stderr,
            )
            return 1

        if args.split_by == "doc":
            split_of, docs_by_split = assign_splits(
                doc_sentence_counts, args.ratios, args.seed
            )
            split_counts = {
                name: {
                    "docs": len(docs_by_split[name]),
                    "sentences": sum(
                        doc_sentence_counts[d] for d in docs_by_split[name]
                    ),
                }
                for name in ("train", "valid", "test")
            }
            print("[i] Rencana split (per dokumen):")
            for name in ("train", "valid", "test"):
                count = split_counts[name]
                print(
                    f"    {name:5s}: {count['docs']:3d} dokumen, "
                    f"{count['sentences']:6,} kalimat"
                )
        else:
            split_of, docs_by_split = {}, {}
            total = stats["output_sentences"]
            n_train = int(total * args.ratios[0])
            n_valid = int(total * args.ratios[1])
            split_counts = {
                "train": {"docs": None, "sentences": n_train},
                "valid": {"docs": None, "sentences": n_valid},
                "test": {
                    "docs": None,
                    "sentences": total - n_train - n_valid,
                },
            }
            print("[i] Rencana split (per kalimat, acak):")
            for name in ("train", "valid", "test"):
                print(
                    f"    {name:5s}: {split_counts[name]['sentences']:6,} kalimat"
                )

        # Validasi IOB2 setelah segmentasi.
        bad = 0
        with temp_path.open("r", encoding="utf-8") as handle:
            for line in handle:
                rec = json.loads(line)
                tags = rec["tags"]
                for i, tag in enumerate(tags):
                    if tag.startswith("I-"):
                        base = "B-" + tag[2:]
                        if i == 0 or tags[i - 1] not in (tag, base):
                            bad += 1
        if bad:
            print(f"[X] Masih ada {bad} pelanggaran IOB2.", file=sys.stderr)
            return 1

        if args.dry_run:
            print("[i] Dry-run: file final tidak ditulis.")
            print(json.dumps(
                {
                    "source_tokens": stats["source_tokens"],
                    "output_tokens": stats["output_tokens"],
                    "output_sentences": stats["output_sentences"],
                    "footer_tokens": stats["footer_tokens"],
                    "iob2_fixes": dict(stats["iob2_fixes"]),
                    "split_counts": split_counts,
                },
                indent=2,
                ensure_ascii=False,
            ))
            return 0

        write_outputs(
            temp_path=temp_path,
            output_dir=output_dir,
            split_of=split_of,
            split_by=args.split_by,
            ratios=args.ratios,
            seed=args.seed,
            stats=stats,
        )
        write_labels(output_dir)

        lengths = stats.pop("sentence_lengths")
        cap = stats["max_tokens"]
        stats["sentence_length"] = {
            "min": min(lengths) if lengths else 0,
            "max": max(lengths) if lengths else 0,
            "mean": round(statistics.mean(lengths), 2) if lengths else 0,
            "median": statistics.median(lengths) if lengths else 0,
            "count": len(lengths),
            "at_max_tokens": (
                sum(1 for length in lengths if length >= cap) if cap else 0
            ),
        }
        stats["source_tag_counts"] = dict(sorted(stats["source_tag_counts"].items()))
        stats["footer_tag_counts"] = dict(sorted(stats["footer_tag_counts"].items()))
        stats["output_tag_counts"] = dict(sorted(stats["output_tag_counts"].items()))
        stats["iob2_fixes"] = dict(sorted(stats["iob2_fixes"].items()))
        stats["label_order"] = LABELS

        with (output_dir / "stats.json").open("w", encoding="utf-8", newline="\n") as fh:
            json.dump(stats, fh, indent=2, ensure_ascii=False)
            fh.write("\n")

        write_readme(output_dir, stats)
        print(f"[OK] Output ditulis ke {output_dir}")
        return 0
    finally:
        try:
            temp_path.unlink()
        except FileNotFoundError:
            pass


if __name__ == "__main__":
    raise SystemExit(main())
