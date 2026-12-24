"""The streaming frames builder: order-preserving, one commit, memory-bounded."""

import lancedb
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from lerobot_lancedb.convert import _frames_reader


def _write_nested(path, start, n, outer_type, rows):
    """A data parquet whose feature is nested lists, e.g. shape (outer, inner)."""
    t = pa.table(
        {
            "index": pa.array(range(start, start + n), pa.int64()),
            "observation.state": pa.array(rows, outer_type),
            "episode_index": pa.array([0] * n, pa.int64()),
        }
    )
    pq.write_table(t, path)


def _write(path, start, n, width=4):
    """A LeRobot-style data parquet: monotonic `index`, a vector feature, a scalar."""
    t = pa.table(
        {
            "index": pa.array(range(start, start + n), pa.int64()),
            "observation.state": pa.array(
                [[float(i)] * width for i in range(start, start + n)], pa.list_(pa.float32())
            ),
            "episode_index": pa.array([0] * n, pa.int64()),
        }
    )
    pq.write_table(t, path)


def test_frames_reader_streams_in_order(tmp_path):
    f0, f1 = tmp_path / "file-000.parquet", tmp_path / "file-001.parquet"
    _write(f0, 0, 10)
    _write(f1, 10, 15)

    tbl = _frames_reader([f0, f1]).read_all()

    # all rows, in index order (row N == frame N), across both files
    assert tbl.num_rows == 25
    assert tbl.column("index").to_pylist() == list(range(25))
    # dotted key renamed, vector feature became a fixed-size list
    assert "observation_state" in tbl.schema.names
    assert "observation.state" not in tbl.schema.names
    field = tbl.schema.field("observation_state")
    assert pa.types.is_fixed_size_list(field.type) and field.type.list_size == 4


def test_frames_reader_keeps_scalar_fixed_size_list_verbatim(tmp_path):
    # Already flat: no rebuild through flatten (which would drop null rows).
    f0 = tmp_path / "file-000.parquet"
    t = pa.table(
        {
            "index": pa.array([0, 1], pa.int64()),
            "observation.state": pa.array([[1.0, 2.0, 3.0, 4.0], None], pa.list_(pa.float32(), 4)),
            "episode_index": pa.array([0, 0], pa.int64()),
        }
    )
    pq.write_table(t, f0)

    tbl = _frames_reader([f0]).read_all()

    assert tbl.schema.field("observation_state").type == pa.list_(pa.float32(), 4)
    assert tbl.column("observation_state").to_pylist() == [[1.0, 2.0, 3.0, 4.0], None]


@pytest.mark.parametrize(
    "outer_type",
    [
        pa.list_(pa.list_(pa.float32())),
        pa.list_(pa.large_list(pa.float32())),
        pa.large_list(pa.large_list(pa.float32())),
        pa.list_(pa.list_(pa.float32(), 3), 2),
    ],
    ids=["list<list>", "list<large_list>", "large_list<large_list>", "fixed_size_list<fixed_size_list>"],
)
def test_frames_reader_flattens_multidimensional_feature(tmp_path, outer_type):
    f0 = tmp_path / "file-000.parquet"
    _write_nested(
        f0,
        0,
        2,
        outer_type,
        [[[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], [[7.0, 8.0, 9.0], [10.0, 11.0, 12.0]]],
    )

    tbl = _frames_reader([f0]).read_all()

    # A (2, 3) feature must become one flat fixed-size list of 6 scalars,
    # row-major, not a fixed-size list of lists (Lance rejects those and the
    # reader's single flatten would only recover 2 values per row).
    field = tbl.schema.field("observation_state")
    assert pa.types.is_fixed_size_list(field.type)
    assert field.type.value_type == pa.float32()
    assert field.type.list_size == 6
    assert tbl.column("observation_state").to_pylist() == [
        [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        [7.0, 8.0, 9.0, 10.0, 11.0, 12.0],
    ]


def test_frames_reader_multidimensional_feature_is_lance_writable(tmp_path):
    # yaak-ai/L2D shape: a large_list inner level. Lance rejects
    # FixedSizeList<LargeList>, so the flattened form must be creatable.
    f0 = tmp_path / "file-000.parquet"
    _write_nested(
        f0,
        0,
        2,
        pa.list_(pa.large_list(pa.float32())),
        [[[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], [[7.0, 8.0, 9.0], [10.0, 11.0, 12.0]]],
    )

    table = lancedb.connect(str(tmp_path / "db")).create_table("frames", _frames_reader([f0]))

    assert table.to_arrow().column("observation_state").to_pylist() == [
        [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        [7.0, 8.0, 9.0, 10.0, 11.0, 12.0],
    ]


def test_frames_reader_rejects_unsorted(tmp_path):
    f0, f1 = tmp_path / "file-000.parquet", tmp_path / "file-001.parquet"
    _write(f0, 0, 10)
    _write(f1, 10, 15)
    # feeding files out of index order must fail loudly, not silently mis-order
    with pytest.raises(ValueError, match="not index-sorted"):
        _frames_reader([f1, f0]).read_all()
