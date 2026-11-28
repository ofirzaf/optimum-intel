#  Copyright 2026 The HuggingFace Team. All rights reserved.
#
#  Licensed under the Apache License, Version 2.0 (the "License");
#  you may not use this file except in compliance with the License.
#  You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
#  Unless required by applicable law or agreed to in writing, software
#  distributed under the License is distributed on an "AS IS" BASIS,
#  WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
#  See the License for the specific language governing permissions and
#  limitations under the License.

import json
import logging
import re
from collections import Counter, defaultdict
from typing import Any, Dict, Iterable, Sequence

from .model_configs import LMInputEmbedsConfigHelper


logger = logging.getLogger(__name__)


def _is_rank3_hidden_output(output, hidden_size: int) -> bool:
    shape = output.get_partial_shape()
    if shape.rank.is_dynamic or len(shape) != 3:
        return False
    last_dim = shape[2]
    return bool(last_dim.is_static and int(last_dim.get_length()) == hidden_size)


def _is_decoder_layer_class(value) -> bool:
    # A recorder names one decoder-layer class, or a tuple of them when a model has several layer types
    return isinstance(value, type) or (
        isinstance(value, tuple) and bool(value) and all(isinstance(item, type) for item in value)
    )


def _hidden_states_recorder(source_model):
    """Return the hidden_states recorder of the model or of its language model, and its decoder-layer classes."""
    for model in (source_model, getattr(getattr(source_model, "model", None), "language_model", None)):
        recorders = getattr(model, "can_record_outputs", {})
        recorder = recorders.get("hidden_states") if isinstance(recorders, dict) else None
        # Transformers accepts either a decoder-layer class directly or an OutputRecorder wrapper.
        decoder_layer_classes = getattr(recorder, "target_class", recorder)
        if _is_decoder_layer_class(decoder_layer_classes):
            return recorder, decoder_layer_classes
    raise ValueError("Transformers does not declare a decoder-layer class for hidden_states.")


def _num_layer_visits(source_model, decoder_config) -> int:
    """Number of decoder-layer runs per forward pass: the layer count, or more for models that run layers again."""
    recorder, _ = _hidden_states_recorder(source_model)
    key = getattr(recorder, "num_hidden_layers_key", "num_hidden_layers")
    return int(getattr(decoder_config, key, decoder_config.num_hidden_layers))


def _discover_decoder_stack(source_model, decoder_config) -> Sequence[str]:
    """Return the one ordered decoder-layer module stack."""
    _, decoder_layer_classes = _hidden_states_recorder(source_model)
    # Composite wrappers can contain multiple decoder stacks; validate one contiguous stack.
    stacks = defaultdict(dict)
    for module_name, module in source_model.named_modules():
        if not isinstance(module, decoder_layer_classes):
            continue
        prefix, separator, raw_index = module_name.rpartition(".")
        if not separator or not raw_index.isdigit():
            continue
        stacks[prefix][int(raw_index)] = module_name

    configured_count = int(decoder_config.num_hidden_layers)
    candidates = {}
    for prefix, indexed_modules in stacks.items():
        indices = sorted(indexed_modules)
        if indices != list(range(configured_count)):
            continue
        candidates[prefix] = [indexed_modules[index] for index in indices]

    if len(candidates) != 1:
        raise ValueError(
            "Expected one contiguous decoder-layer stack, " f"found {len(candidates)}: {sorted(candidates)}."
        )
    return next(iter(candidates.values()))


def _infer_scope_prefix(ops: Iterable[Any], decoder_stack: str, num_layers: int) -> str:
    """Find the activation scope prefix that covers every decoder layer."""
    pattern = re.compile(rf"^(?P<prefix>__module(?:\.[^./]+)*)\.{re.escape(decoder_stack)}\.(?P<index>\d+)(?=[./]|$)")
    prefix_indices = defaultdict(set)
    for op in ops:
        match = pattern.match(op.get_friendly_name())
        if match is not None:
            prefix_indices[match.group("prefix") + "."].add(int(match.group("index")))

    expected_indices = set(range(num_layers))
    scope_prefixes = {
        scope_prefix for scope_prefix, indices in prefix_indices.items() if expected_indices.issubset(indices)
    }
    if len(scope_prefixes) != 1:
        raise ValueError(
            "Expected one OpenVINO activation scope for decoder stack "
            f"{decoder_stack!r}, found {sorted(scope_prefixes)}."
        )
    return next(iter(scope_prefixes))


def _in_scope(name: str, scope: str) -> bool:
    return name == scope or name.startswith((scope + ".", scope + "/"))


def _crossing_outputs(ops: Iterable[Any], source_scope: str, crosses, hidden_size: int):
    """Hidden-state outputs of the ops in ``source_scope`` with a consumer whose name ``crosses`` accepts."""
    candidates = {}
    for producer in ops:
        producer_name = producer.get_friendly_name()
        # Consider only values produced by the current decoder block.
        if not _in_scope(producer_name, source_scope):
            continue
        for output in producer.outputs():
            consumers = output.get_target_inputs()
            if not any(crosses(consumer.get_node().get_friendly_name()) for consumer in consumers):
                continue
            # Ignore cache and attention values that do not have hidden-state shape.
            if _is_rank3_hidden_output(output, hidden_size):
                candidates[(producer_name, int(output.get_index()))] = output
    return candidates


def _boundary_output(
    ops: Iterable[Any],
    source_scope: str,
    target_scope: str,
    hidden_size: int,
):
    """Return the unique hidden-state value crossing from one decoder block to the next."""
    # A block boundary is an output consumed by an operation in the next block.
    candidates = _crossing_outputs(ops, source_scope, lambda name: _in_scope(name, target_scope), hidden_size)
    # Ambiguous boundaries are rejected by the caller.
    return next(iter(candidates.values())) if len(candidates) == 1 else None


def _lm_head_input(ops: Iterable[Any], lm_head_scope: str, hidden_size: int):
    candidates = {}
    for node in ops:
        name = node.get_friendly_name()
        if not _in_scope(name, lm_head_scope):
            continue
        for input_port in node.inputs():
            output = input_port.get_source_output()
            if _is_rank3_hidden_output(output, hidden_size):
                candidates[(output.get_node().get_friendly_name(), int(output.get_index()))] = output
    return next(iter(candidates.values())) if len(candidates) == 1 else None


def _discover_locators_for_scope(
    ops: Iterable[Any],
    producer_counts,
    decoder_modules: Sequence[str],
    lm_head_module: str,
    hidden_size: int,
    scope_prefix: str,
):
    """Resolve one unambiguous producer/output locator for every decoder hidden state."""
    locators = {}
    for layer_id in range(len(decoder_modules) - 1):
        # Each non-final hidden state crosses from this block into the following block.
        output = _boundary_output(
            ops,
            scope_prefix + decoder_modules[layer_id],
            scope_prefix + decoder_modules[layer_id + 1],
            hidden_size,
        )
        # Friendly names are the persistent locator; duplicate producers are unsafe.
        if output is None or producer_counts[output.get_node().get_friendly_name()] != 1:
            return None
        locators[layer_id] = {
            "producer": output.get_node().get_friendly_name(),
            "output_index": int(output.get_index()),
        }

    # The final hidden state is the post-normalization value consumed by lm_head.
    final_output = _lm_head_input(ops, scope_prefix + lm_head_module, hidden_size)
    if final_output is None or producer_counts[final_output.get_node().get_friendly_name()] != 1:
        return None
    locators[len(decoder_modules) - 1] = {
        "producer": final_output.get_node().get_friendly_name(),
        "output_index": int(final_output.get_index()),
    }

    # No two semantic layers may point to the same producer output.
    identities = {(locator["producer"], locator["output_index"]) for locator in locators.values()}
    if len(identities) != len(locators):
        return None
    return locators


def _visit_outputs(ops: Sequence[Any], decoder_modules: Sequence[str], hidden_size: int, scope_prefix: str):
    """
    Return ``(layer_id, output)`` for every decoder-layer run, in the order the runs happen.

    For a model that runs some layers several times (a loop) one layer scope produces one output per run. An
    output of a run is a hidden-width value of the layer scope that is consumed outside of it; the runs are
    ordered by their position in the graph, and each run's output must feed the next one.
    """
    positions = {id(op): index for index, op in enumerate(ops)}
    visits = []
    for layer_id, module in enumerate(decoder_modules):
        scope = scope_prefix + module
        outputs = _crossing_outputs(ops, scope, lambda name: not _in_scope(name, scope), hidden_size)
        visits.extend((positions[id(output.get_node())], layer_id, output) for output in outputs.values())
    visits.sort(key=lambda visit: visit[0])

    def feeds(source, target) -> bool:
        target_node, last_position = target.get_node(), positions[id(target.get_node())]
        pending, seen = [source.get_node()], set()
        while pending:
            node = pending.pop()
            if node is target_node:
                return True
            if id(node) in seen or positions.get(id(node), last_position + 1) > last_position:
                continue
            seen.add(id(node))
            pending.extend(consumer.get_node() for output in node.outputs() for consumer in output.get_target_inputs())
        return False

    if any(not feeds(visits[index][2], visits[index + 1][2]) for index in range(len(visits) - 1)):
        return None
    return [(layer_id, output) for _, layer_id, output in visits]


def _discover_locators_for_visits(
    ops: Sequence[Any],
    producer_counts,
    decoder_modules: Sequence[str],
    lm_head_module: str,
    hidden_size: int,
    scope_prefix: str,
    num_visits: int,
    layer_inputs: bool,
):
    """
    Resolve a locator per decoder-layer run (visit), for models whose layer runs differ from their layers.

    Without ``layer_inputs`` key ``i`` is the output of visit ``i`` and the last key the value consumed by lm_head,
    as for one run per layer. With ``layer_inputs`` key ``k`` is the state passed into visit ``k``: the latest
    output of the previous layer, so the first visit of a repeated layer range gets the state before the range.
    Key ``num_visits`` is then the value consumed by lm_head, and key 0 (the embeddings) is not written.
    """
    visits = _visit_outputs(ops, decoder_modules, hidden_size, scope_prefix)
    if visits is None or len(visits) != num_visits:
        return None
    final_output = _lm_head_input(ops, scope_prefix + lm_head_module, hidden_size)
    if final_output is None:
        return None

    outputs = {}
    if layer_inputs:
        latest_by_layer = {}
        for visit, (layer_id, output) in enumerate(visits):
            if layer_id - 1 in latest_by_layer:
                outputs[visit] = latest_by_layer[layer_id - 1]
            latest_by_layer[layer_id] = output
        outputs[num_visits] = final_output
    else:
        outputs = {visit: output for visit, (_, output) in enumerate(visits[:-1])}
        outputs[num_visits - 1] = final_output

    # Friendly names are the persistent locator; duplicate producers are unsafe. Two keys may share a value:
    # the visits that start a repeated layer range all receive the same state.
    if any(producer_counts[output.get_node().get_friendly_name()] != 1 for output in outputs.values()):
        return None
    return {
        key: {"producer": output.get_node().get_friendly_name(), "output_index": int(output.get_index())}
        for key, output in sorted(outputs.items())
    }


def discover_hidden_state_rt_info(
    source_model, ov_model, decoder_config, layer_inputs: bool = False
) -> Dict[str, Any]:
    """
    Return hidden-state locator metadata without changing ``ov_model``.

    Non-final layers resolve to the hidden-width value crossing into the following
    decoder block. The final layer resolves to the hidden-width value consumed by
    the language-model head.

    Models that run some decoder layers more than once get a locator per layer run instead, see
    `_discover_locators_for_visits`. So do the models in ``layer_inputs`` mode, where draft models read the
    state passed into a layer run instead of its output.
    """

    decoder_modules = _discover_decoder_stack(source_model, decoder_config)
    num_visits = _num_layer_visits(source_model, decoder_config)
    hidden_size = int(decoder_config.hidden_size)
    ops = ov_model.get_ordered_ops()
    scope_prefix = _infer_scope_prefix(ops, decoder_modules[0].rpartition(".")[0], len(decoder_modules))
    lm_heads = [name for name, _ in source_model.named_modules() if name.rsplit(".", 1)[-1] == "lm_head"]
    if len(lm_heads) != 1:
        raise ValueError(f"Expected one lm_head module, found {len(lm_heads)}.")

    producer_counts = Counter(op.get_friendly_name() for op in ops)
    if num_visits == len(decoder_modules) and not layer_inputs:
        locators = _discover_locators_for_scope(
            ops,
            producer_counts,
            decoder_modules,
            lm_heads[0],
            hidden_size,
            scope_prefix,
        )
    else:
        locators = _discover_locators_for_visits(
            ops,
            producer_counts,
            decoder_modules,
            lm_heads[0],
            hidden_size,
            scope_prefix,
            num_visits,
            layer_inputs,
        )
    if locators is None:
        raise ValueError("Could not resolve unambiguous hidden-state boundaries.")

    return {
        "layers": {str(layer_id): locator for layer_id, locator in locators.items()},
    }


def add_hidden_states_rt_info(source_model, ov_model, config: Any, layer_inputs: bool = False):
    """Best-effort hidden-state locator annotation that leaves the graph untouched."""
    hidden_states_rt_info_key = "hidden_states_decoder_layers"

    if not isinstance(config, LMInputEmbedsConfigHelper) and "text-generation" not in (
        getattr(config, "task", "") or ""
    ):
        return

    decoder_config = getattr(config, "_config", None)
    if decoder_config is None:
        return

    try:
        annotation = discover_hidden_state_rt_info(source_model, ov_model, decoder_config, layer_inputs)
        ov_model.set_rt_info(
            json.dumps(annotation, separators=(",", ":")),
            hidden_states_rt_info_key,
        )
    except Exception as error:
        # Discovery is intentionally read-only. On every failure, leave the
        # converted graph and public I/O exactly as the ordinary export produced.
        logger.warning(
            "Skipping hidden-state RT-info annotation; exporting the ordinary model without it: %s",
            error,
        )
