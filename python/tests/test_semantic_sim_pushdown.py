# Licensed to the Apache Software Foundation (ASF) under one
# or more contributor license agreements.  See the NOTICE file
# distributed with this work for additional information
# regarding copyright ownership.  The ASF licenses this file
# to you under the Apache License, Version 2.0 (the
# "License"); you may not use this file except in compliance
# with the License.  You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing,
# software distributed under the License is distributed on an
# "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
# KIND, either express or implied.  See the License for the
# specific language governing permissions and limitations
# under the License.
#

"""SEMANTIC_SIM pushdown must never return a row that fails the predicate.

A relaxed radius scale (< 1) is allowed to skip blocks, trading recall for
pruning. It must not widen the "every row in this block matches" shortcut,
because that shortcut bypasses row-level verification.
"""

import struct

import numpy as np
import pytest

import tsfile
from tsfile import (
    ColumnCategory,
    ColumnSchema,
    TableSchema,
    Tablet,
    TSDataType,
    TsFileReader,
    TsFileTableWriter,
    col,
)

DIM = 16
ROWS = 64
RADIUS_SCALES = [1.0, 0.35, 0.12, 0.05]


def _mmv1_fp32(vec: np.ndarray) -> bytes:
    return b"MMV1" + struct.pack("<HBB", len(vec), 0, 0) + vec.astype("<f4").tobytes()


@pytest.fixture
def spread_chunk(tmp_path):
    """One chunk of unit vectors fanned out from the query direction.

    Similarity to the query falls from 1.0 to 0.5 across the chunk, so the
    centroid sits well above a mid-range threshold while a third of the rows
    sit below it.
    """
    angles = np.linspace(0.0, np.pi / 3.0, ROWS)
    vecs = np.zeros((ROWS, DIM), dtype=np.float32)
    vecs[:, 0] = np.cos(angles)
    vecs[:, 1] = np.sin(angles)
    query = np.zeros(DIM, dtype=np.float32)
    query[0] = 1.0

    tsfile.set_semantic_split_config(0.0, 16, False)
    path = tmp_path / "semantic_spread.tsfile"
    schema = TableSchema(
        "frames",
        [
            ColumnSchema("device", TSDataType.STRING, ColumnCategory.TAG),
            ColumnSchema("emb", TSDataType.BLOB, ColumnCategory.FIELD),
        ],
    )
    with TsFileTableWriter(str(path), schema) as writer:
        tablet = Tablet(["device", "emb"], [TSDataType.STRING, TSDataType.BLOB], ROWS)
        for i in range(ROWS):
            tablet.add_timestamp(i, i)
            tablet.add_value_by_index(0, i, "d0")
            tablet.add_value_by_index(1, i, _mmv1_fp32(vecs[i]))
        writer.write_table(tablet)
    try:
        yield path, vecs @ query, query
    finally:
        tsfile.set_semantic_split_config(0.0, 16, True)


def _query_timestamps(path, expr):
    tsfile.reset_semantic_pruning_stats()
    got = []
    with TsFileReader(str(path)) as reader, reader.query_table(
        "frames", ["emb"], field_filter=expr
    ) as result:
        while result.next():
            got.append(int(result.get_value_by_index(1)))
    return got, tsfile.get_semantic_pruning_stats()


@pytest.mark.parametrize("radius_scale", RADIUS_SCALES)
def test_relaxed_radius_does_not_admit_rows_below_threshold(spread_chunk, radius_scale):
    path, sims, query = spread_chunk
    tau = 0.75
    expected = np.flatnonzero(sims >= tau).tolist()
    assert 0 < len(expected) < ROWS

    got, stats = _query_timestamps(
        path, col("emb").semantic_sim(query, tau, radius_scale=radius_scale)
    )

    assert stats["chunks_pruned"] == 0
    assert got == expected


@pytest.mark.parametrize("radius_scale", RADIUS_SCALES)
def test_relaxed_radius_does_not_admit_rows_above_negated_threshold(
    spread_chunk, radius_scale
):
    path, sims, query = spread_chunk
    tau = 0.9
    expected = np.flatnonzero(sims < tau).tolist()
    assert 0 < len(expected) < ROWS

    got, stats = _query_timestamps(
        path, ~col("emb").semantic_sim(query, tau, radius_scale=radius_scale)
    )

    assert stats["chunks_pruned"] == 0
    assert got == expected
