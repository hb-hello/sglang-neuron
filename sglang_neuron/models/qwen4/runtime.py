# SPDX-License-Identifier: Apache-2.0
"""The platform runtime with each request's recurrent state slot added to the graph inputs."""

from contextlib import contextmanager

import torch

from sglang_neuron.backend.device_io import upload_many
from sglang_neuron.model_executor.graph_runner import NeuronModelRuntime
from sglang_neuron.model_executor.runtime_init import neuron_device
from sglang_neuron.models.qwen35.runtime import track_slot_of


class Qwen4Runtime(NeuronModelRuntime):
    _batch = None  # the running step's SGLang batch, None while warming up

    def run_prefill(self, fb, *args, **kwargs):
        with self._serving(fb):
            return super().run_prefill(fb, *args, **kwargs)

    def run_decode(self, fb, *args, **kwargs):
        with self._serving(fb):
            return super().run_decode(fb, *args, **kwargs)

    @contextmanager
    def _serving(self, fb):
        self._batch = fb
        try:
            yield
        finally:
            self._batch = None

    def build_model_inputs(
        self,
        md,
        token_ids: torch.Tensor,
        bucket: int,
        temperatures: torch.Tensor | None = None,
        token_plan=None,
        seeds: torch.Tensor | None = None,
        filters: torch.Tensor | None = None,
        *,
        context: int | None = None,
    ) -> dict:
        out = super().build_model_inputs(
            md,
            token_ids,
            bucket,
            temperatures,
            token_plan,
            seeds,
            filters,
            context=context,
        )
        table = self.model_runner.req_to_token_pool
        pool, fb = table.mamba_pool, self._batch
        slots = []
        if fb is not None:
            requests = fb.req_pool_indices[: md.batch_size].cpu()
            slots = table.get_mamba_indices(requests).tolist()
        # Padded rows read the zero slot and write the sink, which no request owns.
        padding = (1 if md.is_prefill else bucket) - len(slots)
        reads = slots + [0] * padding
        writes = slots + [pool.sink_slot] * padding
        if md.is_prefill:
            # A whole chunk also leaves its final state in SGLang's tracking slot for the radix tree.
            sink, size = pool.sink_slot, pool.size
            writes.append(sink if fb is None else track_slot_of(fb, sink, size))
        out["state_reads"], out["state_writes"] = upload_many(
            [torch.tensor(reads), torch.tensor(writes)], neuron_device()
        )
        return out
