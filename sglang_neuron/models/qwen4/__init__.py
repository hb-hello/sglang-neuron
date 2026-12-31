# SPDX-License-Identifier: Apache-2.0
"""Qwen4 MoE, short-context text inference.

ngram.py and ngram_device.py are from vllm-project/vllm-neuron PR 296
(cfa04e9, contrib/models/qwen4_exp/src/qwen4_exp_neuron, Apache-2.0).
decode_e4m3 in layers.py is adapted from parallel.py in the same port.
The layer equations follow that port and Transformers' modeling_qwen4_moe
(Copyright 2026 The Qwen Team and HuggingFace Inc., Apache-2.0).
"""
