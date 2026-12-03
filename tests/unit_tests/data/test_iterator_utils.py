# Copyright (c) 2025, NVIDIA CORPORATION.  All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Tests for iterator utilities."""

from collections import deque
from unittest.mock import Mock, patch

import pytest
from megatron.core.rerun_state_machine import RerunDataIterator, RerunMode

from megatron.bridge.data.iterator_utils import PrefetchIterator, make_data_iterator_list, prefetch_batches


def test_make_data_iterator_list_single_chunk():
    """Test that single chunk returns iterator as-is."""
    data = iter([1, 2, 3, 4, 5])
    model = ["single_chunk"]

    result = make_data_iterator_list(model, data)

    # Should return the same iterator
    assert result is data
    assert next(result) == 1
    assert next(result) == 2


def test_make_data_iterator_list_multiple_chunks():
    """Test that multiple chunks get caching iterators."""
    data = iter([{"batch": 1}, {"batch": 2}, {"batch": 3}])
    model = ["chunk1", "chunk2", "chunk3"]  # 3 virtual pipeline stages

    result = make_data_iterator_list(model, data)

    # Should return a list of iterators
    assert isinstance(result, list)
    assert len(result) == 3

    # All iterators should yield the same data (cached)
    batch1_chunk0 = next(result[0])  # Main iterator fetches and caches
    batch1_chunk1 = next(result[1])  # Proxy reads from cache
    batch1_chunk2 = next(result[2])  # Proxy reads from cache

    assert batch1_chunk0 == {"batch": 1}
    assert batch1_chunk1 == {"batch": 1}
    assert batch1_chunk2 == {"batch": 1}

    # Next batch
    batch2_chunk0 = next(result[0])
    batch2_chunk1 = next(result[1])
    batch2_chunk2 = next(result[2])

    assert batch2_chunk0 == {"batch": 2}
    assert batch2_chunk1 == {"batch": 2}
    assert batch2_chunk2 == {"batch": 2}


def test_make_data_iterator_list_two_chunks():
    """Test with 2 virtual pipeline stages."""
    data = iter(range(10))
    model = ["chunk1", "chunk2"]

    result = make_data_iterator_list(model, data)

    assert isinstance(result, list)
    assert len(result) == 2

    # Iterate through several batches
    for expected_val in range(5):
        val0 = next(result[0])
        val1 = next(result[1])
        assert val0 == expected_val
        assert val1 == expected_val


def test_make_data_iterator_list_supports_out_of_order_chunks():
    """Test that later chunks can consume before earlier chunks."""
    data = iter([{"batch": 1}, {"batch": 2}])
    model = ["chunk1", "chunk2"]

    result = make_data_iterator_list(model, data)

    assert next(result[1]) == {"batch": 1}
    assert next(result[0]) == {"batch": 1}
    assert next(result[1]) == {"batch": 2}
    assert next(result[0]) == {"batch": 2}


def test_make_data_iterator_list_preserves_existing_chunk_iterators():
    """Test that already-partitioned model-chunk iterators are not wrapped again."""
    data = [iter([{"chunk": 0}]), iter([{"chunk": 1}])]
    model = ["chunk1", "chunk2"]

    result = make_data_iterator_list(model, data)

    assert next(result[0]) == {"chunk": 0}
    assert next(result[1]) == {"chunk": 1}
    assert result is data


def test_make_data_iterator_list_empty_model_list():
    """Test with empty model list."""
    data = iter([1, 2, 3])
    model = []

    result = make_data_iterator_list(model, data)

    # Empty list should return the iterator as-is
    assert result is data


def test_make_data_iterator_list_exhaust_iterator():
    """Test that StopIteration propagates correctly."""
    data = iter([1, 2])
    model = ["chunk1", "chunk2"]

    result = make_data_iterator_list(model, data)

    # Consume all data
    assert next(result[0]) == 1
    assert next(result[1]) == 1
    assert next(result[0]) == 2
    assert next(result[1]) == 2

    # Should raise StopIteration
    with pytest.raises(StopIteration):
        next(result[0])


class CountingSource:
    """Iterator over `items` that records how many reads it served.

    An item that is an exception is raised instead of returned, and reading on past the end
    raises StopIteration, so tests can check that errors and exhaustion stay in order.
    """

    def __init__(self, items):
        self.items = list(items)
        self.reads = 0

    def __iter__(self):
        return self

    def __next__(self):
        if self.reads >= len(self.items):
            self.reads += 1
            raise StopIteration
        item = self.items[self.reads]
        self.reads += 1
        if isinstance(item, Exception):
            raise item
        return item


class StatefulSource(CountingSource):
    """Source that checkpoints its own position, like the MLPerf/Energon loaders."""

    def save_state(self):
        return {"reads": self.reads}


class TestPrefetchIterator:
    """Order and error semantics of PrefetchIterator."""

    def test_passes_through_without_prefetch(self):
        source = CountingSource(range(3))
        assert list(PrefetchIterator(source)) == [0, 1, 2]

    def test_prefetch_reads_exactly_the_requested_depth(self):
        source = CountingSource(range(10))
        it = PrefetchIterator(source)

        it.prefetch(3)
        assert source.reads == 3
        it.prefetch(3)
        assert source.reads == 3, "a full buffer must not read further"
        assert next(it) == 0
        it.prefetch(3)
        assert source.reads == 4
        it.prefetch(0)
        assert source.reads == 4

    def test_interleaved_prefetch_preserves_order(self):
        it = PrefetchIterator(CountingSource(range(20)))
        consumed = []
        for _ in range(5):
            consumed += [next(it) for _ in range(3)]
            it.prefetch(3)
        assert consumed == list(range(15))

    def test_exhaustion_is_raised_after_buffered_items(self):
        source = CountingSource(range(2))
        it = PrefetchIterator(source)

        it.prefetch(5)
        it.prefetch(5)
        assert source.reads == 3, "prefetch must stop at the first StopIteration"
        assert next(it) == 0
        assert next(it) == 1
        with pytest.raises(StopIteration):
            next(it)

    def test_error_is_raised_at_its_position_and_reading_resumes(self):
        error = ValueError("corrupt sample")
        source = CountingSource([0, 1, error, 3])
        it = PrefetchIterator(source)

        it.prefetch(4)
        assert source.reads == 3, "prefetch must not read past an error"
        assert next(it) == 0
        assert next(it) == 1
        with pytest.raises(ValueError) as raised:
            next(it)
        assert raised.value is error
        assert next(it) == 3, "the source is read again once the held error was delivered"

    def test_held_stop_iteration_is_delivered_once(self):
        queue = deque([0])

        class QueueSource:
            def __next__(self):
                if not queue:
                    raise StopIteration
                return queue.popleft()

        it = PrefetchIterator(QueueSource())
        it.prefetch(2)
        assert next(it) == 0
        with pytest.raises(StopIteration):
            next(it)
        queue.append(1)
        assert next(it) == 1, "a source that can be read again after StopIteration still works"

    def test_keyboard_interrupt_is_not_held(self):
        class InterruptedSource:
            def __next__(self):
                raise KeyboardInterrupt

        with pytest.raises(KeyboardInterrupt):
            PrefetchIterator(InterruptedSource()).prefetch(1)


class TestPrefetchBatches:
    """Wrapping rules of prefetch_batches."""

    @pytest.mark.parametrize("data_iterator", [None, [], [None, None], iter(range(3))])
    def test_ignores_anything_but_rerun_iterators(self, data_iterator):
        prefetch_batches(data_iterator, 2)
        if hasattr(data_iterator, "__next__"):
            assert next(data_iterator) == 0

    def test_wraps_below_the_rerun_iterator_and_reads_ahead(self):
        source = CountingSource(range(10))
        rerun_iterator = RerunDataIterator(source)

        prefetch_batches(rerun_iterator, 2)

        assert isinstance(rerun_iterator.iterable, PrefetchIterator)
        assert rerun_iterator.iterable.source is source
        assert source.reads == 2
        assert [next(rerun_iterator) for _ in range(3)] == [0, 1, 2]

    def test_wrapping_is_idempotent(self):
        source = CountingSource(range(10))
        rerun_iterator = RerunDataIterator(source)

        prefetch_batches(rerun_iterator, 2)
        wrapper = rerun_iterator.iterable
        next(rerun_iterator)
        prefetch_batches(rerun_iterator, 2)

        assert rerun_iterator.iterable is wrapper
        assert wrapper.source is source
        assert source.reads == 3

    def test_training_loop_sees_the_unprefetched_sequence(self):
        num_microbatches = 4
        rerun_iterator = RerunDataIterator(CountingSource(range(30)))
        consumed = []
        for _ in range(6):
            consumed += [next(rerun_iterator) for _ in range(num_microbatches)]
            prefetch_batches(rerun_iterator, num_microbatches)
        assert consumed == list(range(24))

    def test_leaves_stateful_sources_alone(self):
        source = StatefulSource(range(10))
        rerun_iterator = RerunDataIterator(source)

        with pytest.warns(UserWarning, match="save_state"):
            prefetch_batches(rerun_iterator, 2)

        assert rerun_iterator.iterable is source
        assert source.reads == 0
        assert rerun_iterator.iterable.save_state() == {"reads": 0}

    def test_model_chunks_with_distinct_sources_are_each_prefetched(self):
        sources = [CountingSource(range(10)), CountingSource(range(10, 20))]
        rerun_iterators = [RerunDataIterator(source) for source in sources]

        prefetch_batches(rerun_iterators, 3)

        assert [source.reads for source in sources] == [3, 3]
        assert next(rerun_iterators[0]) == 0
        assert next(rerun_iterators[1]) == 10

    def test_model_chunks_sharing_a_source_share_one_wrapper(self):
        source = CountingSource(range(10))
        rerun_iterators = [RerunDataIterator(source), RerunDataIterator(source)]

        prefetch_batches(rerun_iterators, 3)
        prefetch_batches(rerun_iterators, 3)

        assert rerun_iterators[0].iterable is rerun_iterators[1].iterable
        assert source.reads == 3
        assert [next(rerun_iterators[0]), next(rerun_iterators[1]), next(rerun_iterators[0])] == [0, 1, 2]

    def test_mixed_stateful_and_plain_sources(self):
        plain, stateful = CountingSource(range(10)), StatefulSource(range(10))
        rerun_iterators = [RerunDataIterator(plain), RerunDataIterator(stateful), None]

        with pytest.warns(UserWarning, match="save_state"):
            prefetch_batches(rerun_iterators, 2)

        assert plain.reads == 2
        assert stateful.reads == 0
        assert rerun_iterators[1].iterable is stateful

    def test_rerun_replay_only_holds_consumed_batches(self):
        rerun_iterator = RerunDataIterator(CountingSource(range(10)))
        state_machine = Mock(get_mode=Mock(return_value=RerunMode.VALIDATE_RESULTS))

        with patch("megatron.core.rerun_state_machine.get_rerun_state_machine", return_value=state_machine):
            assert [next(rerun_iterator), next(rerun_iterator)] == [0, 1]
            prefetch_batches(rerun_iterator, 2)
            assert rerun_iterator.saved_microbatches == [0, 1]

            rerun_iterator.rewind()
            assert [next(rerun_iterator), next(rerun_iterator)] == [0, 1]
            rerun_iterator.advance()
            assert [next(rerun_iterator), next(rerun_iterator)] == [2, 3]
            assert rerun_iterator.saved_microbatches == [2, 3]
