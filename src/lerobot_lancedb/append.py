"""lerobot-lance-append: add episodes to a converted Lance dataset in place.

Without this, adding newly recorded episodes (e.g. policy rollouts in a data flywheel) means merging the native
datasets and converting the whole set again, which gets slower as the dataset grows.

    lerobot-lance-append --root ./pusht-lance --src ./recorded/ep0 ./recorded/ep1 --append-id gen0

    receipt = append_dataset("./pusht-lance", ["./recorded/ep0", "./recorded/ep1"], "gen0")

lance_root: a dataset written by lerobot-lance-convert with copied videos (meta/, frames.lance, videos.lance,
            meta.lance). External-video datasets (``lance_external_bases``) are refused.
src_roots:  one native LeRobot v3.0 dataset, or a list of them, whose features match the dataset's. A list is
            appended as ONE commit, in list order: one frames/videos/commits version and one new meta/episodes file
            however many sources there are. Existing rows and videos are never rewritten or re-encoded.
append_id:  stable id chosen by the caller; a retry passes the same id and the same sources.

Commit protocol:
1. recover() any half-finished append (see below).
2. If commits.lance already holds append_id: same source digest -> return the stored receipt (idempotent retry);
   different digest -> refuse.
3. Read and validate every source (frames, videos, episode rows, stats) and build the new metadata, then write
   meta/append_journal.json atomically: append_id + table versions before the write. Nothing past this point reads
   a source, so a bad source fails before the dataset changes.
4. frames.add(), videos.add(): new rows only; nothing already in the dataset is rewritten or re-encoded.
5. commits.add(one row) -- THE commit point, a single Lance table commit. The row is a full snapshot: frames and
   videos versions, the new meta/episodes file bytes, info.json, stats.json, the tasks digest, the receipt.
6. Materialize the row into meta/ (episodes file, stats.json, info.json, all atomic replaces), refresh meta.lance,
   delete the journal.

recover(): journal present and its append_id is in commits -> roll forward (redo step 6 from the row).
Not in commits -> roll the two tables back to the journal versions with Lance restore(); meta/ was not touched.

Limits:
- One writer at a time, no lock. restore() is a new head commit and would clobber another writer.
- Readers must not open the dataset while an append runs: LeRobot loads meta/ file by file and the frames table
  lazily, so a reader in the window sees mixed versions. Upstream fix: readers resolve one commit row and checkout
  its versions (needs DatasetInfo/reader changes in LeRobot).
- Only all-train datasets and sources (splits == train 0:N); new tasks are refused.
- Only the data files a source's meta/episodes references are read (other parquet files are orphans, as in
  lerobot-lance-convert); their rows must be exactly those episodes, numbered from 0.
- Sources must not change while an append runs: the digest is taken first and the files are read after.
- Feature check: dtype, shape, fps, and `names` where both sides declare them. Units/frames/relative-vs-absolute
  actions are not described in LeRobot metadata, so they cannot be checked here.
- meta.lance is rewritten whole and the videos key column is scanned per append: O(history metadata), small for
  PushT, not for 100k-episode datasets.
- Quantile stats aggregate as LeRobot does (min/max envelope of q-values, not global quantiles).
- No fsync: crash-consistent against process death, not power loss.
"""
import argparse
import hashlib
import io
import json
import os
import shutil
import time
from pathlib import Path

import lancedb
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from lerobot.datasets.compute_stats import aggregate_stats
from lerobot.datasets.io_utils import load_stats
from lerobot.datasets.utils import serialize_dict

from .mp4_index import sample_index_from_mp4
from .reader import (
    FRAMES_TABLE,
    META_TABLE,
    VIDEO_BLOB_COLUMN,
    VIDEOS_TABLE,
    build_video_byte_index,
    to_lance_column,
)

JOURNAL = "append_journal.json"
COMMITS = "commits"


def _read_json(path):
    return json.loads(Path(path).read_text())


def _write_atomic(path, data: bytes):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_bytes(data)
    os.replace(tmp, path)


def _episodes(root, last_only=False):
    """Episode metadata files in the order LeRobot loads them (sorted chunk-XXX/file-XXX), and their rows.

    last_only: read just the last file. Appends need only the newest row and the schema; reading every file made
    each append O(number of appends) (measured on the 2026-12-10 GPU run: 0.33 -> 0.66 s per append)."""

    files = sorted((Path(root) / "meta" / "episodes").glob("*/*.parquet"))
    read = files[-1:] if last_only else files
    return files, pd.concat(pd.read_parquet(f) for f in read).sort_values("episode_index", ignore_index=True)


def _db(lance_root):

    return lancedb.connect(str(lance_root))


def _has_commits(lance_root):
    """Whether commits.lance holds a version. A crash inside the first append's create_table can leave a directory
    without a manifest: lancedb lists that table but cannot open it, and it holds no commit."""
    return any((Path(lance_root) / f"{COMMITS}.lance" / "_versions").glob("*.manifest"))


def _commit_row(lance_root, db, append_id):
    if not _has_commits(lance_root):
        return None
    rows = db.open_table(COMMITS).search().where(f"append_id = '{append_id}'").limit(2).to_list()
    if len(rows) > 1:
        raise RuntimeError(f"commits holds append_id {append_id} twice")
    return rows[0] if rows else None


def _materialize(lance_root, row):
    meta = Path(lance_root) / "meta"
    _write_atomic(meta / row["episodes_file"], row["episodes_parquet"])
    _write_atomic(meta / "stats.json", row["stats_json"].encode())
    _write_atomic(meta / "info.json", row["info_json"].encode())
    _refresh_meta_table(lance_root)


def recover(lance_root):
    """Finish or undo a half-finished append. Returns 'forward', 'back' or None."""
    journal_path = Path(lance_root) / "meta" / JOURNAL
    if not journal_path.exists():
        return None
    journal = _read_json(journal_path)
    db = _db(lance_root)
    row = _commit_row(lance_root, db, journal["append_id"])
    if row is not None:
        _materialize(lance_root, row)
        outcome = "forward"
    else:
        for name, version in journal["versions"].items():
            table = db.open_table(name)
            if table.version != version:
                table.checkout(version)
                table.restore()  # A new head version equal to `version`; history stays.
        outcome = "back"
    journal_path.unlink()
    return outcome


def _refresh_meta_table(lance_root):

    meta = Path(lance_root) / "meta"
    files = sorted(f for f in meta.rglob("*") if f.is_file() and f.name != JOURNAL and not f.name.endswith(".tmp"))
    schema = pa.schema([pa.field("path", pa.string()), pa.field("data", pa.large_binary())])
    rows = pa.Table.from_pylist([{"path": f.relative_to(meta).as_posix(), "data": f.read_bytes()} for f in files],
                                schema=schema)
    _db(lance_root).create_table(META_TABLE, rows, mode="overwrite")


def source_digest(src_roots):
    """sha256 over every file of the source datasets, in order (index + relative path + bytes). Hidden files
    (.DS_Store, editor swap files) are skipped so they do not make a retry look like other data."""
    digest = hashlib.sha256()
    for i, root in enumerate(src_roots):
        if not Path(root).is_dir():
            raise FileNotFoundError(f"source dataset {root} does not exist")
        for f in sorted(p for p in Path(root).rglob("*")
                        if p.is_file() and not any(part.startswith(".") for part in p.relative_to(root).parts)):
            digest.update(f"{i}/{f.relative_to(root).as_posix()}".encode() + b"\0"
                          + hashlib.sha256(f.read_bytes()).digest())
    return digest.hexdigest()


def _check_compatible(info, src_info):
    if info["fps"] != src_info["fps"]:
        raise ValueError(f"fps differs: dataset {info['fps']}, source {src_info['fps']}")
    if set(info["features"]) != set(src_info["features"]):
        raise ValueError(f"feature keys differ: {sorted(set(info['features']) ^ set(src_info['features']))}")
    for key, feature in info["features"].items():
        mine = src_info["features"][key]
        if (mine["dtype"], list(mine["shape"])) != (feature["dtype"], list(feature["shape"])):
            raise ValueError(f"feature {key} differs: dataset {feature}, source {mine}")
        if feature.get("names") is not None and mine.get("names") is not None and feature["names"] != mine["names"]:
            raise ValueError(f"feature {key} axis names differ: dataset {feature['names']}, source {mine['names']}")
    for name, i in (("dataset", info), ("source", src_info)):
        n = i["total_episodes"]
        if i.get("splits", {"train": f"0:{n}"}) != {"train": f"0:{n}"}:
            raise ValueError(f"only all-train datasets are supported; {name} splits are {i['splits']}")


def _frames_rows(src_root, src_info, src_eps, frames_schema, frame_offset, episode_offset, task_map):
    """The source's frame rows in the frames table's schema, shifted to follow the current dataset.

    Reads only the data files src_eps references, and checks the rows are exactly those episodes, numbered from 0
    and contiguous, since the shift assumes it."""
    files = sorted({(int(c), int(f)) for c, f in zip(src_eps["data/chunk_index"], src_eps["data/file_index"],
                                                     strict=True)})
    table = pa.concat_tables(
        pq.read_table(Path(src_root) / src_info["data_path"].format(chunk_index=c, file_index=f)) for c, f in files)
    table = table.sort_by("index")
    lengths = (src_eps["dataset_to_index"] - src_eps["dataset_from_index"]).tolist()
    if (src_eps["episode_index"].tolist() != list(range(len(src_eps)))
            or src_eps["dataset_from_index"].tolist() != [0, *src_eps["dataset_to_index"].tolist()[:-1]]
            or table["index"].to_pylist() != list(range(table.num_rows))
            or table["episode_index"].to_pylist() != [e for e, n in enumerate(lengths) for _ in range(n)]):
        raise ValueError(f"{src_root}: data rows do not match meta/episodes (episodes and frames must be numbered "
                         "from 0 and contiguous)")
    shifted = {
        "index": pc.add(table["index"], frame_offset).combine_chunks(),
        "episode_index": pc.add(table["episode_index"], episode_offset).combine_chunks(),
        "task_index": pa.array([task_map[t] for t in table["task_index"].to_pylist()], pa.int64()),
    }
    columns = []
    for field in frames_schema:
        source_name = next((n for n in table.column_names if to_lance_column(n) == field.name), None)
        if source_name is None:
            raise ValueError(f"source has no column for frames.{field.name}")
        col = shifted[source_name] if source_name in shifted else table[source_name].combine_chunks()
        if pa.types.is_fixed_size_list(field.type) and not pa.types.is_fixed_size_list(col.type):
            if col.null_count:  # flatten() drops nulls, so the rows would shift.
                raise ValueError(f"{src_root}: column {source_name} has null rows")
            col = pa.FixedSizeListArray.from_arrays(col.flatten(), field.type.list_size)
        columns.append(col.cast(field.type))
    return pa.Table.from_arrays(columns, schema=frames_schema)


def _after(chunk, file, chunks_size):
    """The (chunk, file) after this one: LeRobot puts chunks_size files in a chunk."""
    return (chunk, file + 1) if file + 1 < chunks_size else (chunk + 1, 0)


def _video_rows(sources, videos, video_keys, chunks_size):
    """New videos.lance rows for every mp4 the sources' episodes reference, and their (chunk, file) in the dataset.

    sources: [(src_root, src_info, src_eps)]; remap is keyed (source index, video key, chunk, file)."""

    existing = videos.search().select(["video_key", "chunk_index", "file_index"]).limit(None).to_arrow().to_pylist()
    rows, remap = [], {}
    for key in video_keys:
        mine = [r for r in existing if r["video_key"] == key]
        last = max(((r["chunk_index"], r["file_index"]) for r in mine), default=None)
        chunk, next_file = (0, 0) if last is None else _after(*last, chunks_size)
        for i, (src_root, src_info, src_eps) in enumerate(sources):
            src_files = sorted({(int(c), int(f)) for c, f in zip(src_eps[f"videos/{key}/chunk_index"],
                                                                 src_eps[f"videos/{key}/file_index"], strict=True)})
            for c, f in src_files:
                mp4 = Path(src_root) / src_info["video_path"].format(video_key=key, chunk_index=c, file_index=f)
                data = mp4.read_bytes()
                rows.append({"video_key": key, "chunk_index": chunk, "file_index": next_file,
                             **build_video_byte_index(mp4), VIDEO_BLOB_COLUMN: data,
                             "sample_index": sample_index_from_mp4(data)})
                remap[(i, key, c, f)] = (chunk, next_file)
                chunk, next_file = _after(chunk, next_file, chunks_size)
    # The blob column goes in as its storage type (large_binary); Lance encodes it into the blob column on write,
    # as lerobot-lance-convert does.
    schema = pa.schema([pa.field(VIDEO_BLOB_COLUMN, pa.large_binary()) if f.name == VIDEO_BLOB_COLUMN else f
                        for f in videos.schema])
    return pa.Table.from_pylist(rows, schema=schema), remap


def _next_episodes_file(ep_files, chunks_size):
    """The path after the last existing one, in the order LeRobot loads them (sorted chunk-XXX/file-XXX)."""
    last = ep_files[-1]
    chunk, file = int(last.parent.name.split("-")[1]), int(last.stem.split("-")[1])
    chunk, file = _after(chunk, file, chunks_size)
    if chunk > 999 or file > 999:
        raise ValueError("episodes metadata ran out of 3-digit chunk/file names")
    return chunk, file, f"episodes/chunk-{chunk:03d}/file-{file:03d}.parquet"


def append_dataset(lance_root, src_roots, append_id):

    started = time.monotonic()
    lance_root = Path(lance_root)
    src_roots = [Path(src_roots)] if isinstance(src_roots, (str, Path)) else [Path(r) for r in src_roots]
    if not src_roots:
        raise ValueError("nothing to append")
    if "'" in append_id:
        raise ValueError("append_id must not contain quotes")
    meta = lance_root / "meta"
    recovered = recover(lance_root)
    digest = source_digest(src_roots)
    db = _db(lance_root)
    done = _commit_row(lance_root, db, append_id)
    if done is not None:
        if done["source_digest"] != digest:
            raise ValueError(f"append_id {append_id} was committed with different source content")
        return {**json.loads(done["receipt_json"]), "replayed": True, "recovered": recovered,
                "seconds": round(time.monotonic() - started, 2)}

    info = _read_json(meta / "info.json")
    if info.get("storage_format") != "lance":
        raise ValueError(f"{lance_root} is not a Lance dataset")
    if info.get("lance_external_bases"):
        raise ValueError(f"{lance_root} references external videos; append supports datasets converted with "
                         "--video-mode copy")
    tasks_bytes = (meta / "tasks.parquet").read_bytes()
    tasks = pd.read_parquet(io.BytesIO(tasks_bytes))
    sources = []  # (src_root, src_info, src_eps, task_map)
    for src_root in src_roots:
        src_info = _read_json(src_root / "meta" / "info.json")
        _check_compatible(info, src_info)
        src_tasks = pd.read_parquet(src_root / "meta" / "tasks.parquet")
        missing = set(src_tasks.index) - set(tasks.index)
        if missing:
            raise ValueError(f"source tasks not in the dataset (adding tasks is not implemented): {sorted(missing)[:3]}")
        task_map = {int(i): int(tasks.loc[t, "task_index"]) for t, i in src_tasks["task_index"].items()}
        sources.append((src_root, src_info, _episodes(src_root)[1], task_map))

    video_keys = [k for k, f in info["features"].items() if f["dtype"] == "video"]
    frames = db.open_table(FRAMES_TABLE)
    videos = db.open_table(VIDEOS_TABLE) if video_keys else None
    n_frames, n_eps = info["total_frames"], info["total_episodes"]
    if frames.count_rows() != n_frames:
        raise RuntimeError(f"frames table has {frames.count_rows()} rows, meta declares {n_frames}; not appending")
    ep_files, eps = _episodes(lance_root, last_only=True)
    if int(eps["episode_index"].iloc[-1]) != n_eps - 1 or int(eps["dataset_to_index"].iloc[-1]) != n_frames:
        raise RuntimeError("last episode metadata row does not end at the dataset totals")
    # Recordings carry per-episode quantile stats (stats/<feature>/q01...) that older datasets such as
    # lerobot/pusht lack. They only feed stats aggregation, which uses stats.json; keep the dataset's columns.
    for _, _, src_eps, _ in sources:
        differ = set(src_eps.columns) ^ set(eps.columns)
        if any(not c.startswith("stats/") for c in differ) or set(eps.columns) - set(src_eps.columns):
            raise ValueError(f"episode metadata columns differ: {sorted(differ)[:5]}")
    ep_chunk, ep_file, episodes_file = _next_episodes_file(ep_files, info["chunks_size"])

    parts, frame_off, ep_off, ep_rows = [], n_frames, n_eps, []
    for i, (src_root, src_info, src_eps, task_map) in enumerate(sources):
        part = _frames_rows(src_root, src_info, src_eps, frames.schema, frame_off, ep_off, task_map)
        rows = src_eps.copy()
        rows["episode_index"] += ep_off
        rows["dataset_from_index"] += frame_off
        rows["dataset_to_index"] += frame_off
        ep_rows.append((i, rows))
        parts.append(part)
        frame_off += part.num_rows
        ep_off += len(src_eps)
    new_frames = pa.concat_tables(parts)
    new_videos, remap = None, {}
    if videos is not None:
        new_videos, remap = _video_rows([(r, i, e) for r, i, e, _ in sources], videos, video_keys,
                                        info["chunks_size"])
    for i, rows in ep_rows:
        for key in video_keys:
            mapped = [remap[(i, key, int(c), int(f))] for c, f in zip(rows[f"videos/{key}/chunk_index"],
                                                                     rows[f"videos/{key}/file_index"], strict=True)]
            rows[f"videos/{key}/chunk_index"] = [c for c, _ in mapped]
            rows[f"videos/{key}/file_index"] = [f for _, f in mapped]
    rows = pd.concat([r for _, r in ep_rows], ignore_index=True)
    # data/ paths mean nothing in a Lance dataset (frames live in frames.lance); keep the convention of the rows
    # already there. meta/episodes points at the new file.
    for col in ("data/chunk_index", "data/file_index"):
        rows[col] = eps[col].iloc[-1]
    rows["meta/episodes/chunk_index"], rows["meta/episodes/file_index"] = ep_chunk, ep_file
    schema = pq.read_schema(ep_files[-1])
    buf = io.BytesIO()
    pq.write_table(pa.Table.from_pandas(rows[schema.names], schema=schema, preserve_index=False), buf)

    stats = aggregate_stats([load_stats(lance_root), *(load_stats(r) for r in src_roots)])
    info["total_episodes"] = n_eps + len(rows)
    info["total_frames"] = n_frames + new_frames.num_rows
    info["splits"] = {"train": f"0:{info['total_episodes']}"}

    versions = {FRAMES_TABLE: frames.version, **({VIDEOS_TABLE: videos.version} if videos is not None else {})}
    _write_atomic(meta / JOURNAL, json.dumps({"append_id": append_id, "versions": versions}).encode())
    frames.add(new_frames)
    if new_videos is not None:
        videos.add(new_videos)
    if os.environ.get("LANCE_APPEND_CRASH") == "after_tables":  # Test hook.
        raise RuntimeError("simulated crash after table writes")

    receipt = {"append_id": append_id, "source_digest": digest, "sources": len(src_roots), "episodes": len(rows),
               "frames": new_frames.num_rows, "videos": 0 if new_videos is None else new_videos.num_rows,
               "first_episode": n_eps,
               "total_episodes": info["total_episodes"], "total_frames": info["total_frames"],
               "frames_version": frames.version, "videos_version": videos.version if videos is not None else None,
               "episodes_file": episodes_file,
               # Single writer: the commit below is the next commits version (1 when it creates the table).
               "commits_version": db.open_table(COMMITS).version + 1 if _has_commits(lance_root) else 1}
    row = {"append_id": append_id, "source_digest": digest, "parent_total_episodes": n_eps,
           "frames_version": frames.version, "videos_version": receipt["videos_version"] or -1,
           "episodes_file": episodes_file, "episodes_parquet": buf.getvalue(),
           "info_json": json.dumps(info, indent=4), "stats_json": json.dumps(serialize_dict(stats), indent=4),
           "tasks_sha256": hashlib.sha256(tasks_bytes).hexdigest(), "receipt_json": json.dumps(receipt)}
    commit_schema = pa.schema([
        ("append_id", pa.string()), ("source_digest", pa.string()), ("parent_total_episodes", pa.int64()),
        ("frames_version", pa.int64()), ("videos_version", pa.int64()), ("episodes_file", pa.string()),
        ("episodes_parquet", pa.large_binary()), ("info_json", pa.string()), ("stats_json", pa.string()),
        ("tasks_sha256", pa.string()), ("receipt_json", pa.string())])
    table = pa.Table.from_pylist([row], schema=commit_schema)
    if _has_commits(lance_root):
        db.open_table(COMMITS).add(table)  # Commit point.
    else:
        shutil.rmtree(lance_root / f"{COMMITS}.lance", ignore_errors=True)  # Left by a crash in create_table.
        db.create_table(COMMITS, table)  # Commit point (first append).
    if os.environ.get("LANCE_APPEND_CRASH") == "after_commit":  # Test hook.
        raise RuntimeError("simulated crash after commit")
    _materialize(lance_root, row)
    (meta / JOURNAL).unlink()
    return {**receipt, "replayed": False, "recovered": recovered, "seconds": round(time.monotonic() - started, 2)}


def main(argv=None):

    parser = argparse.ArgumentParser(
        prog="lerobot-lance-append", description="Append native LeRobot v3.0 datasets to a converted Lance dataset.")
    parser.add_argument("--root", required=True, help="Lance dataset written by lerobot-lance-convert")
    parser.add_argument("--src", nargs="+", required=True, help="native LeRobot dataset dir(s), appended as one commit")
    parser.add_argument("--append-id", required=True, help="stable id; rerunning with the same id and sources is a no-op")
    args = parser.parse_args(argv)
    print(json.dumps(append_dataset(args.root, args.src, args.append_id), indent=2))


if __name__ == "__main__":
    main()
