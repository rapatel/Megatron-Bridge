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

"""Iterator utilities for virtual pipeline parallelism and reading training data ahead."""

import warnings
from collections import deque
from typing import Iterator, TypeVar

from megatron.core.rerun_state_machine import RerunDataIterator


DataT = TypeVar("DataT")
ModelT = TypeVar("ModelT")


def make_data_iterator_list(
    model: list[ModelT], data_iterator: Iterator[DataT] | list[Iterator[DataT]]
) -> Iterator[DataT] | list[Iterator[DataT]]:
    """Convert data iterator into form expected by Megatron with virtual pipeline parallelism.

    With interleaved/virtual pipeline parallelism, Megatron expects a list of one data
    iterator per model chunk. Each model chunk independently gets data from its data
    iterator, so we need to interact with the data iterator multiple times for each
    microbatch step. Instead of incorporating this logic into the data loader, we lazily
    cache the source iterator by microbatch index and expose one cache view per model chunk.

    Args:
        model: List of model chunks (when virtual PP is used) or single-element list
        data_iterator: Iterator yielding microbatch data, or an existing list of
            per-model-chunk iterators

    Returns:
        If model has only 1 chunk: returns the iterator as-is
        If model has multiple chunks: returns a list of iterators with caching behavior
            - Each iterator can advance independently
            - All iterators see the same microbatch sequence regardless of scheduler order

    Example:
        >>> # With virtual PP size = 2 (model has 2 chunks)
        >>> iters = make_data_iterator_list(model=[chunk1, chunk2], data_iterator=iter(microbatches))
        >>> # len(iters) == 2
        >>> # Both iters[0] and iters[1] will yield the same microbatch data
        >>> batch_from_chunk0 = next(iters[0])  # Fetches from data_iterator, caches
        >>> batch_from_chunk1 = next(iters[1])  # Reads from cache, same data
    """
    # Single model chunk or an already-partitioned iterator list - no caching needed
    if not isinstance(model, list) or len(model) <= 1 or isinstance(data_iterator, list):
        return data_iterator

    class SharedCache:
        """Shared lazy cache over an iterator.

        Any model chunk may be scheduled first. Fetching by index fills the cache
        up to that position, so all chunk iterators see the same microbatch
        sequence without assuming chunk 0 advances first.
        """

        def __init__(self, iterator: Iterator[DataT]):
            self.iterator = iterator
            self.cache: list[DataT] = []

        def get(self, index: int) -> DataT:
            """Return the cached value at index, reading the source iterator if needed."""
            while len(self.cache) <= index:
                self.cache.append(next(self.iterator))
            return self.cache[index]

    class CacheView:
        """Per-model-chunk iterator view into a shared cache."""

        def __init__(self, cache: SharedCache):
            self.cache = cache
            self.index = 0

        def __iter__(self) -> Iterator[DataT]:
            return self

        def __next__(self) -> DataT:
            """Return the next value for this chunk from the shared cache."""
            val = self.cache.get(self.index)
            self.index += 1
            return val

    shared_cache = SharedCache(data_iterator)
    return [CacheView(shared_cache) for _ in model]


class PrefetchIterator(Iterator[DataT]):
    """Iterator that can read ahead of its consumer.

    Items read by `prefetch` are returned by `__next__` in their original order. If the source
    raises (including `StopIteration`) while prefetching, the exception is raised to the consumer
    at the same position, after the items read before it, so the consumer sees exactly the
    sequence it would have read from the source directly.
    """

    def __init__(self, source: Iterator[DataT]):
        self.source = source
        self._buffer: deque[DataT] = deque()
        self._error: Exception | None = None

    def __iter__(self) -> "PrefetchIterator[DataT]":
        return self

    def __next__(self) -> DataT:
        if self._buffer:
            return self._buffer.popleft()
        if self._error is not None:
            error, self._error = self._error, None
            raise error
        return next(self.source)

    def prefetch(self, num_items: int) -> None:
        """Read from the source until `num_items` items are buffered or the source raises."""
        while self._error is None and len(self._buffer) < num_items:
            try:
                self._buffer.append(next(self.source))
            except Exception as error:  # noqa: BLE001 - re-raised to the consumer in order.
                self._error = error


def prefetch_batches(data_iterator: RerunDataIterator | list[RerunDataIterator] | None, num_batches: int) -> None:
    """Read up to `num_batches` microbatches ahead from each training data iterator.

    The read-ahead happens below each `RerunDataIterator`, whose source is wrapped in a
    `PrefetchIterator` on first use, so its replay buffer only ever holds the batches the
    training step consumed. Iterators sharing a source share one wrapper. Sources that
    checkpoint their own position (`save_state`) are left alone: reading ahead would move the
    saved position past batches that were never trained on.

    Args:
        data_iterator: The training data iterator, a list of them (one per model chunk), or
            None on ranks that do not read data.
        num_batches: Number of microbatches to hold ahead of the consumer.
    """
    iterators = data_iterator if isinstance(data_iterator, list) else [data_iterator]
    wrapper_of_source: dict[int, PrefetchIterator] = {}
    to_prefetch: dict[int, PrefetchIterator] = {}
    for rerun_iterator in iterators:
        if not isinstance(rerun_iterator, RerunDataIterator):
            continue
        wrapper = rerun_iterator.iterable
        if not isinstance(wrapper, PrefetchIterator):
            source = wrapper
            if hasattr(source, "save_state"):
                warnings.warn(
                    "prefetch_next_step_batches is ignored for a data iterator that saves its own "
                    "state (save_state), as reading ahead would checkpoint unconsumed batches.",
                    stacklevel=2,
                )
                continue
            if id(source) not in wrapper_of_source:
                wrapper_of_source[id(source)] = PrefetchIterator(source)
            wrapper = rerun_iterator.iterable = wrapper_of_source[id(source)]
        to_prefetch[id(wrapper)] = wrapper
    for wrapper in to_prefetch.values():
        wrapper.prefetch(num_batches)
