"""lerobot-lance-append: same result as merge + full re-convert, and safe to crash and retry.

Fixtures are tiny synthetic LeRobot v3.0 datasets (one 32x32 camera, a 2-d state) built in place, like
test_convert_external.py. "Recordings" are single-episode datasets with the same features, which is what a
policy rollout recorder produces.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import av
import lancedb
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from lerobot.datasets.dataset_metadata import LeRobotDatasetMetadata
from lerobot.datasets.dataset_tools import merge_datasets
from lerobot.datasets.lerobot_dataset import LeRobotDataset

from lerobot_lancedb import LanceDBDataset
from lerobot_lancedb.append import JOURNAL, _next_episodes_file, append_dataset, main, recover
from lerobot_lancedb.convert import convert

FPS = 10
VIDEO_KEY = "observation.images.top"


def _write_video(path: Path, frames: int, shade: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with av.open(str(path), "w") as container:
        stream = container.add_stream("libx264", rate=FPS)
        stream.width = stream.height = 32
        stream.pix_fmt = "yuv420p"
        stream.options = {"g": "5", "preset": "ultrafast", "crf": "0"}
        for i in range(frames):
            img = np.full((32, 32, 3), (shade + i * 7) % 255, dtype=np.uint8)
            for packet in stream.encode(av.VideoFrame.from_ndarray(img, format="rgb24")):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)


def _make_dataset(root: Path, lengths: list[int], seed: int, names=("x", "y")) -> Path:
    """A native dataset with one parquet and one mp4 per episode, and real per-episode stats."""
    rng = np.random.default_rng(seed)
    meta = LeRobotDatasetMetadata.create(
        repo_id=f"local/{root.name}",
        fps=FPS,
        features={
            "observation.state": {"dtype": "float32", "shape": (2,), "names": {"axes": list(names)}},
            "action": {"dtype": "float32", "shape": (2,), "names": {"axes": list(names)}},
            VIDEO_KEY: {"dtype": "video", "shape": (32, 32, 3), "names": ["height", "width", "channels"]},
        },
        root=root,
    )
    meta.save_episode_tasks(["push"])
    start, arrays = 0, []
    for ep, n in enumerate(lengths):
        state = rng.uniform(-1, 1, (n, 2)).astype(np.float32) * (seed + 1)
        action = rng.uniform(-1, 1, (n, 2)).astype(np.float32)
        arrays.append((ep, n, start, state, action))
        stats = {
            key: {"min": v.min(0), "max": v.max(0), "mean": v.mean(0), "std": v.std(0), "count": np.array([n])}
            for key, v in (("observation.state", state), ("action", action))
        }
        meta.save_episode(
            episode_index=ep,
            episode_length=n,
            episode_tasks=["push"],
            episode_stats=stats,
            episode_metadata={
                "data/chunk_index": 0,
                "data/file_index": ep,
                "dataset_from_index": start,
                "dataset_to_index": start + n,
                f"videos/{VIDEO_KEY}/chunk_index": 0,
                f"videos/{VIDEO_KEY}/file_index": ep,
                f"videos/{VIDEO_KEY}/from_timestamp": 0.0,
                f"videos/{VIDEO_KEY}/to_timestamp": n / FPS,
            },
        )
        start += n
    meta.finalize()
    for ep, n, start, state, action in arrays:
        data_file = root / meta.get_data_file_path(ep)
        data_file.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(
            pa.table(
                {
                    "index": pa.array(range(start, start + n), pa.int64()),
                    "episode_index": pa.array([ep] * n, pa.int64()),
                    "task_index": pa.array([0] * n, pa.int64()),
                    "timestamp": pa.array([i / FPS for i in range(n)], pa.float32()),
                    "frame_index": pa.array(range(n), pa.int64()),
                    "observation.state": pa.array(state.tolist(), pa.list_(pa.float32())),
                    "action": pa.array(action.tolist(), pa.list_(pa.float32())),
                }
            ),
            data_file,
        )
        _write_video(root / meta.get_video_file_path(ep, VIDEO_KEY), n, shade=seed * 40 + ep * 13)
    return root


@pytest.fixture
def world(tmp_path):
    """A base dataset converted to Lance, two recordings, and the rebuilt reference (merge all + convert)."""
    base = _make_dataset(tmp_path / "base", [12, 9], seed=0)
    recs = [_make_dataset(tmp_path / f"rec{i}", [n], seed=i + 1) for i, n in enumerate((7, 11))]
    lance = tmp_path / "base-lance"
    convert(lance, root=base, video_mode="copy")
    merged = merge_datasets(
        [LeRobotDataset(f"local/{p.name}", root=p) for p in [base, *recs]],
        output_repo_id="local/merged",
        output_dir=tmp_path / "merged",
        concatenate_videos=False,
    )
    rebuilt = tmp_path / "rebuilt-lance"
    convert(rebuilt, root=merged.root, video_mode="copy")
    return {"tmp": tmp_path, "base": base, "recs": recs, "lance": lance, "rebuilt": rebuilt}


def _frames(root):
    return lancedb.connect(str(root)).open_table("frames").to_arrow().sort_by("index")


def _meta_bytes(root):
    meta = Path(root) / "meta"
    return {f.relative_to(meta).as_posix(): f.read_bytes() for f in meta.rglob("*") if f.is_file()}


def _crash(monkeypatch, stage, *args):
    monkeypatch.setenv("LANCE_APPEND_CRASH", stage)
    with pytest.raises(RuntimeError, match="simulated crash"):
        append_dataset(*args)
    monkeypatch.delenv("LANCE_APPEND_CRASH")


def _same_items(a_root, b_root):
    a, b = LanceDBDataset(root=a_root), LanceDBDataset(root=b_root)
    assert len(a) == len(b)
    for i in sorted({0, len(a) - 1, *range(18, 26)}):  # base/recording boundary and the last frame
        x, y = a[i], b[i]
        for key, v in y.items():
            if hasattr(v, "shape"):
                assert (x[key] == v).all(), f"item {i} differs in {key}"


def test_one_commit_append_equals_merge_and_reconvert(world):
    receipt = append_dataset(world["lance"], world["recs"], "gen0")
    assert (receipt["sources"], receipt["episodes"], receipt["frames"]) == (2, 2, 18)
    assert (receipt["first_episode"], receipt["total_episodes"], receipt["total_frames"]) == (2, 4, 39)
    got, want = _frames(world["lance"]), _frames(world["rebuilt"])
    assert got.schema == want.schema
    for name in got.column_names:
        assert got[name].equals(want[name]), f"frames column {name} differs"
    info = json.loads((world["lance"] / "meta" / "info.json").read_text())
    assert (info["total_episodes"], info["total_frames"], info["splits"]) == (4, 39, {"train": "0:4"})
    stats = json.loads((world["lance"] / "meta" / "stats.json").read_text())
    ref = json.loads((world["rebuilt"] / "meta" / "stats.json").read_text())
    for feature in ("observation.state", "action"):
        for name in ("min", "max", "mean", "std", "count"):
            np.testing.assert_allclose(stats[feature][name], ref[feature][name], rtol=1e-5, atol=1e-6)
    _same_items(world["lance"], world["rebuilt"])
    # One commit: one new episodes file and one row in the commits table, however many sources.
    assert len(list((world["lance"] / "meta" / "episodes").rglob("*.parquet"))) == 2
    assert lancedb.connect(str(world["lance"])).open_table("commits").count_rows() == 1


def test_part_by_part_appends_equal_one_commit(world, tmp_path):
    other = tmp_path / "part-by-part"
    shutil.copytree(world["lance"], other)
    append_dataset(world["lance"], world["recs"], "gen0")
    for i, rec in enumerate(world["recs"]):
        append_dataset(other, rec, f"gen0-part{i}")
    a, b = _frames(world["lance"]), _frames(other)
    for name in a.column_names:
        assert a[name].equals(b[name])
    _same_items(world["lance"], other)


def test_crash_before_commit_rolls_back(world, monkeypatch):
    before, rows = _meta_bytes(world["lance"]), _frames(world["lance"]).num_rows
    _crash(monkeypatch, "after_tables", world["lance"], world["recs"], "gen0")
    assert _frames(world["lance"]).num_rows > rows  # the crash hook fired after the table write
    assert recover(world["lance"]) == "back"
    assert _frames(world["lance"]).num_rows == rows
    assert _meta_bytes(world["lance"]) == before
    assert len(LanceDBDataset(root=world["lance"])) == rows


def test_crash_after_commit_rolls_forward_and_retry_does_not_duplicate(world, monkeypatch):
    _crash(monkeypatch, "after_commit", world["lance"], world["recs"], "gen0")
    receipt = append_dataset(world["lance"], world["recs"], "gen0")
    assert receipt["replayed"] and receipt["recovered"] == "forward"
    assert _frames(world["lance"]).num_rows == 39
    assert not (world["lance"] / "meta" / JOURNAL).exists()
    _same_items(world["lance"], world["rebuilt"])


def test_retry_after_success_is_a_no_op_and_reused_id_with_other_data_is_refused(world):
    first = append_dataset(world["lance"], world["recs"], "gen0")
    (world["recs"][0] / ".DS_Store").write_bytes(b"x")  # Hidden files are not source data.
    again = append_dataset(world["lance"], world["recs"], "gen0")
    assert again["replayed"] and again["frames_version"] == first["frames_version"]
    assert {k: again[k] for k in first if k not in ("replayed", "seconds")} == {
        k: v for k, v in first.items() if k not in ("replayed", "seconds")}  # Same receipt, commits_version too.
    assert first["commits_version"] == lancedb.connect(str(world["lance"])).open_table("commits").version
    assert _frames(world["lance"]).num_rows == 39
    with pytest.raises(ValueError, match="different source content"):
        append_dataset(world["lance"], world["recs"][:1], "gen0")
    second = append_dataset(world["lance"], world["recs"][:1], "gen1")
    assert second["commits_version"] == lancedb.connect(str(world["lance"])).open_table("commits").version


def test_refuses_incompatible_datasets(world, tmp_path):
    swapped = _make_dataset(tmp_path / "swapped", [5], seed=9, names=("y", "x"))
    with pytest.raises(ValueError, match="axis names differ"):
        append_dataset(world["lance"], swapped, "bad-names")
    split = tmp_path / "split-lance"
    shutil.copytree(world["lance"], split)
    info = json.loads((split / "meta" / "info.json").read_text())
    info["splits"] = {"train": "0:1", "test": "1:2"}
    (split / "meta" / "info.json").write_text(json.dumps(info))
    with pytest.raises(ValueError, match="only all-train"):
        append_dataset(split, world["recs"], "bad-split")
    test_rec = tmp_path / "test-rec"  # A test-split source must not become training data.
    shutil.copytree(world["recs"][0], test_rec)
    info = json.loads((test_rec / "meta" / "info.json").read_text())
    info["splits"] = {"test": "0:1"}
    (test_rec / "meta" / "info.json").write_text(json.dumps(info))
    with pytest.raises(ValueError, match="source splits"):
        append_dataset(world["lance"], test_rec, "bad-source-split")
    external = tmp_path / "external-lance"
    shutil.copytree(world["lance"], external)
    info = json.loads((external / "meta" / "info.json").read_text())
    info["lance_external_bases"] = {"1": {"uri": "s3://bucket/ds"}}
    (external / "meta" / "info.json").write_text(json.dumps(info))
    with pytest.raises(ValueError, match="external videos"):
        append_dataset(external, world["recs"], "bad-external")


def test_reads_only_referenced_data_files_and_refuses_misnumbered_rows(world, tmp_path):
    recs = [tmp_path / "orphan-rec0", world["recs"][1]]
    shutil.copytree(world["recs"][0], recs[0])
    data = sorted((recs[0] / "data").rglob("*.parquet"))[0]
    shutil.copy(data, data.with_name("file-099.parquet"))  # Not in meta/episodes: skipped, as convert does.
    append_dataset(world["lance"], recs, "gen0")
    got, want = _frames(world["lance"]), _frames(world["rebuilt"])
    for name in got.column_names:
        assert got[name].equals(want[name]), f"frames column {name} differs"
    shifted = tmp_path / "shifted-rec"
    shutil.copytree(world["recs"][1], shifted)
    data = sorted((shifted / "data").rglob("*.parquet"))[0]
    table = pq.read_table(data)
    pq.write_table(table.set_column(0, "index", pa.array([i + 5 for i in table["index"].to_pylist()])), data)
    with pytest.raises(ValueError, match="do not match meta/episodes"):
        append_dataset(world["lance"], shifted, "gen1")


def test_recovers_from_a_crash_inside_the_first_commits_create_table(world, monkeypatch):
    _crash(monkeypatch, "after_tables", world["lance"], world["recs"], "gen0")
    (world["lance"] / "commits.lance" / "data").mkdir(parents=True)  # Half-created table: no manifest.
    receipt = append_dataset(world["lance"], world["recs"], "gen0")
    assert receipt["recovered"] == "back" and not receipt["replayed"]
    assert _frames(world["lance"]).num_rows == 39
    assert lancedb.connect(str(world["lance"])).open_table("commits").count_rows() == 1
    _same_items(world["lance"], world["rebuilt"])


def test_video_files_roll_over_to_the_next_chunk(world):
    info_path = world["lance"] / "meta" / "info.json"
    info = json.loads(info_path.read_text())
    info["chunks_size"] = 2  # The base already fills chunk 0 with its two episode videos.
    info_path.write_text(json.dumps(info, indent=4))
    append_dataset(world["lance"], world["recs"], "gen0")
    videos = lancedb.connect(str(world["lance"])).open_table("videos").search().select(
        ["chunk_index", "file_index"]).limit(None).to_list()
    assert sorted((r["chunk_index"], r["file_index"]) for r in videos) == [(0, 0), (0, 1), (1, 0), (1, 1)]
    _same_items(world["lance"], world["rebuilt"])


def test_episodes_files_keep_lerobot_load_order_across_chunks():
    paths = [Path("episodes/chunk-000/file-000.parquet")]
    for _ in range(5):
        paths.append(Path(_next_episodes_file(paths, chunks_size=2)[2]))
    assert paths == sorted(paths) and paths[2].as_posix() == "episodes/chunk-001/file-000.parquet"


def test_cli(world, capsys):
    main(["--root", str(world["lance"]), "--src", *map(str, world["recs"]), "--append-id", "gen0"])
    assert json.loads(capsys.readouterr().out)["total_episodes"] == 4
