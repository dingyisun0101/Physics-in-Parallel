#!/usr/bin/env python3
"""Inventory the effect/return contract of every all-feature public signature.

Consumes audit_public_api.py's rustdoc catalog. It executes no numerical workload.
Receiver/destination ownership determines the general rule; the explicit families
below distinguish lifecycle, commands, observations, I/O and language protocols.
The accompanying EFFECT-AUDIT.md records the substantive source review.
"""
from pathlib import Path
import argparse
import collections
import hashlib
import json
import re

ROOT = Path(__file__).resolve().parents[2]
CATALOG = ROOT / 'tests/staged-math-consumer/public_api_catalog.json'
LEDGER = ROOT / 'tests/staged-math-consumer/public_effect_catalog.json'


def function_parts(signature):
    """Read the outer function parameters/return, including generic Fn bounds."""
    found = re.search(r'\bfn\s+(\w+)', signature)
    if not found:
        return None
    name = found.group(1)
    position = found.end()
    while position < len(signature) and signature[position].isspace():
        position += 1
    if position < len(signature) and signature[position] == '<':
        depth = 1
        position += 1
        while depth:
            character = signature[position]
            if character == '<':
                depth += 1
            elif character == '>' and signature[position-1] != '-':
                depth -= 1
            position += 1
    position = signature.index('(', position)
    start = position + 1
    depth = 1
    position += 1
    while depth:
        if signature[position] == '(':
            depth += 1
        elif signature[position] == ')':
            depth -= 1
        position += 1
    parameters = signature[start:position-1]
    tail = signature[position:].strip()
    result = tail[2:].strip() if tail.startswith('->') else '()'
    result = re.split(r'\s+where\s+', result)[0].strip()
    return name, parameters, result


def writer_arguments(signature):
    """Split ResultWriter's two outer arguments, preserving nested codomain types."""
    found = re.search(r'ResultWriter\s*<', signature)
    if not found:
        return None
    depth = 1
    start = found.end()
    separator = None
    position = start
    while depth:
        character = signature[position]
        if character == '<':
            depth += 1
        elif character == '>' and signature[position-1] != '-':
            depth -= 1
        elif character == ',' and depth == 1 and separator is None:
            separator = position
        position += 1
    return (signature[start:separator].strip(), signature[separator+1:position-1].strip()) if separator else None


def classify(signature, parts):
    """Classify the implemented ownership/effect, not a method-name prefix alone."""
    name, parameters, result = parts
    first = parameters.split(',', 1)[0].strip()
    writer = writer_arguments(signature)
    source_type, destination_type = writer if writer else (None, None)
    if re.search(r'\bimpl\b.*\b(?:Debug|Display|Error|Clone|Copy|PartialEq|Eq|Hash|PartialOrd|Ord|Iterator|ExactSizeIterator|FusedIterator|From|TryFrom|AsRef|Borrow|Default)\b.*\bfor\b', signature.split(' :: ')[0]):
        return 'language_protocol', 'standard_trait_contract'
    if name == 'materialize':
        return 'initialize_existing_receiver', 'unit_status'
    if name in {'instantiate', 'instantiate_from_checkpoint'}:
        return 'create_independent_instance', 'new_owner'
    if name.startswith('prepare'):
        return 'capture_preparation_or_io_plan', 'new_plan_or_recipe'
    if name in {'serialize', 'deserialize'}:
        return 'serde_protocol', 'serializer_result_or_new_decoded_value'
    if name in {'observe', 'observe_object', 'observe_element', 'observe_positions', 'observe_candidate_pairs', 'observe_native', 'observe_weights', 'checkpoint', 'encoded_object', 'capture_from'}:
        return 'capture_independent_observation', 'new_snapshot_or_record'
    if name == 'execute' and 'PreparedDeserialization' in signature:
        return 'read_external_source', 'new_definition_or_encoded_value'
    if name in {'execute', 'write_to', 'write_all'} and '&mut self' not in first:
        return 'external_io_or_synchronization', 'status_or_receipt'
    if name == 'write_result_to':
        return 'complete_explicit_destination_operation', 'expression_update_or_ready_result_by_source_and_destination'
    if 'PendingOperation<' in result:
        if name.startswith('with_'):
            return 'configure_pending_mathematical_operation', 'replacement_pending_description'
        return 'describe_mathematical_operation', 'non_executable_pending_description'
    if writer:
        # Consuming the request builder does not consume a borrowed operand.
        if name.startswith('with_'):
            return 'configure_operation_request', 'replacement_request'
        if 'ThisObject' in destination_type or '&mut ' in destination_type:
            if 'Update' in result:
                return 'describe_future_existing_destination_write', 'new_deferred_command'
            return 'write_existing_destination', 'unit_status_or_meaningful_receipt'
        if 'NewObject' in destination_type:
            if source_type.startswith('&'):
                return 'create_independent_mathematical_result', 'new_result_or_definition'
            return 'consume_source_for_new_mathematical_result', 'new_result_or_original_source_on_documented_failure'
        return 'describe_result_destination', 'new_request_or_typed_result'
    if name.startswith('try_clone') or name == 'independent_copy':
        return 'create_independent_result', 'new_owner_or_definition'
    if name.startswith('try_into') or name.startswith('into_'):
        return 'consume_and_transfer_or_convert', 'moved_value_or_new_owner'
    if name in {'view', 'view_mut', 'split_views_mut', 'element_view', 'renamed_view', 'reindexed_view', 'permuted_view'}:
        return 'describe_or_borrow_selected_access', 'new_capability_or_mapping'
    if re.match(r'(?:&(?:\x27\w+\s+)?)?mut self\b', first) or '&mut self' in first:
        return 'change_existing_receiver', 'unit_status' if result in {'()', 'Result<()>'} else 'receipt_or_borrowed_capability'
    if '&mut ' in parameters:
        return 'change_explicit_mutable_argument', 'unit_status_or_meaningful_receipt'
    if name in {'real_to_complex_workspace', 'complex_to_real_workspace', 'forward_scratch', 'inverse_scratch', 'zeroed_signal', 'zeroed_spectrum'}:
        return 'allocate_workspace_or_buffer', 'new_independent_workspace_or_buffer'
    if name in {'define', 'with_name', 'without_name', 'input_schema', 'initializers_from', 'vector'} or name.endswith('_definition'):
        return 'construct_descriptor_or_deferred_value', 'new_descriptor_recipe_or_definition'
    if name in {'embed', 'embed_in_domain', 'convert_as', 'convert_exact_as'}:
        return 'explicit_domain_or_representation_conversion', 'new_value_or_definition'
    if name in {'addition', 'subtraction', 'multiplication', 'division', 'conjugation', 'negation', 'square_root', 'magnitude', 'squared_magnitude', 'absolute_value', 'conjunction', 'disjunction', 'euclidean_division', 'euclidean_remainder', 'floor_division', 'ceiling', 'floor', 'nearest_integer', 'truncation', 'validate', 'unit_as', 'uniform_index', 'standard_normal_as'} or name.startswith('ieee_') or name == 'validate_ieee':
        return 'evaluate_represented_value', 'new_native_value_or_status'
    if name in {'name', 'seed_encoding', 'version', 'probability', 'mean', 'standard_deviation', 'resolved_rng', 'maximum', 'minimum', 'encode_seed', 'ensure_supported', 'method', 'seed', 'common_difference', 'first_term', 'domain_name', 'element_bytes', 'native_value', 'codomain'}:
        return 'inspect_or_extract_value', 'metadata_or_represented_value'
    if name.startswith('for_each_'):
        return 'readonly_traversal_with_user_callback', 'status_or_callback_result'
    if first == 'self' or first.startswith('self:'):
        return 'consume_descriptor_request_or_value', 'replacement_descriptor_request_or_result'
    if first.startswith('&') and 'self' in first:
        return 'inspect_existing_value_or_evaluate_readonly_request', 'borrowed_metadata_or_computed_value'
    return 'construct_value_or_evaluate_native_capability', 'new_descriptor_or_native_value'


def audit(data):
    """Cover exported declarations and every recorded own overload without sampling."""
    records = []
    exports = []
    violations = []
    for page, item in data['items'].items():
        exports.append(dict(item=page, declarations_and_data=len(item['fields_and_variants'])))
        signatures = []
        declaration = item['declaration']
        if re.search(r'/(?:fn)\.', '/' + page):
            signatures.append(('declaration', declaration))
        for member, overloads in item['methods'].items():
            signatures.extend((member, signature) for signature in overloads)
        for member, signature in signatures:
            parts = function_parts(signature)
            if parts is None:
                records.append(dict(item=page, member=member, signature=signature,
                                    effect='associated_metadata', returned_value='metadata_or_type_contract'))
                continue
            name, parameters, result = parts
            effect, returned = classify(signature, parts)
            records.append(dict(item=page, member=member, signature=signature,
                                effect=effect, returned_value=returned))
            if name == 'materialize' and ('&mut self' not in parameters or result.replace(' ', '') != 'Result<()>'):
                violations.append(dict(item=page, signature=signature, problem='materialize must mutate its receiver and return Result<()>'))
            if name in {'instantiate', 'instantiate_from_checkpoint'} and result.replace(' ', '') in {'()', 'Result<()>'}:
                violations.append(dict(item=page, signature=signature, problem='an independent-instance factory must return its new owner'))
    counts = collections.Counter(record['effect'] for record in records)
    return dict(format='staged-math.public-effects.v1', scope=data['scope'],
                source_catalog_sha256=hashlib.sha256(CATALOG.read_bytes()).hexdigest(),
                exported_items=len(exports), signatures_and_associated_items=len(records),
                classified=len(records), effect_counts=dict(sorted(counts.items())),
                violations=violations, declarations=exports, signatures=records)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--write', action='store_true')
    arguments = parser.parse_args()
    result = audit(json.loads(CATALOG.read_text()))
    assert not result['violations'], result['violations']
    payload = json.dumps(result, indent=2) + '\n'
    if arguments.write:
        LEDGER.write_text(payload)
    else:
        assert LEDGER.read_text() == payload, 'Effect inventory is stale; review and regenerate it.'
    print(json.dumps({key: result[key] for key in ['exported_items', 'signatures_and_associated_items', 'classified', 'effect_counts', 'violations']}, indent=2))


if __name__ == '__main__':
    main()
