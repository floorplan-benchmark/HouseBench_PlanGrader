"""Validate unified opening classification and determine interior visual-opening mode without recognizing specific models or native files."""
from copy import deepcopy
from .geometry_rules import require


def merge_visual_context(generated, supplied):
    visual = deepcopy(supplied or {})
    from .unresolved_openings import collect, FIELD
    unresolved = collect(generated, visual)
    if unresolved is not None:
        visual[FIELD] = unresolved
    if 'opening_category' not in generated:
        require('opening_evidence' not in generated, 'opening_evidence provided without opening_category')
        return visual or None
    category = generated['opening_category']
    evidence = generated.get('opening_evidence')
    require(category in {'none', 'doors', 'doors_windows'}, 'opening_category must be none, doors, or doors_windows')
    require(isinstance(evidence, dict) and evidence.get('schema') == 'opening_evidence/1.1',
            'Missing or unsupported opening_evidence/1.1 schema')
    require(evidence.get('basis') and evidence.get('origin') and evidence.get('source_sha256'),
            'opening_evidence is missing basis, origin, or source_sha256')
    for key in ['door_count', 'front_door_count', 'interior_door_count', 'window_count']:
        require(type(evidence.get(key)) is int and evidence[key] >= 0, 'Invalid opening count for: ' + key)
    doors, windows = evidence['door_count'], evidence['window_count']
    require(doors == evidence['front_door_count'] + evidence['interior_door_count'],
            'door_count does not equal front_door_count + interior_door_count')
    require(type(evidence.get('has_doors')) is bool and evidence['has_doors'] == bool(doors)
            and type(evidence.get('has_windows')) is bool and evidence['has_windows'] == bool(windows),
            'has_doors/has_windows flags conflict with opening counts')
    require(evidence.get('classification_basis') == 'generation_capability' and evidence.get('capability_profile'),
            'opening_evidence/1.1 requires classification_basis=generation_capability and capability_profile')
    sd, sw = evidence.get('supports_doors'), evidence.get('supports_windows')
    require(type(sd) is bool and type(sw) is bool and (not sw or sd), 'Invalid supports_doors/supports_windows capability flags')
    expected = 'doors_windows' if sw else 'doors' if sd else 'none'
    require(category == expected, 'opening_category conflicts with declared generation capabilities')
    require((not doors or sd) and (not windows or sw), 'Actual openings conflict with declared generation capabilities')
    information = evidence.get('interior_openings')
    require(information in {'none', 'complete', 'partial'}, 'Invalid interior_openings status')
    require(evidence.get('source_status') in {'completed', 'partial', 'failed'},
            'Invalid opening postprocessing source_status')
    require(information != 'complete' or evidence['source_status'] == 'completed',
            'Cannot declare complete interior_openings unless source_status is completed')
    require(information != 'none' or evidence['interior_door_count'] == 0,
            'interior_openings=none conflicts with non-zero interior_door_count')
    effective = 'partial' if unresolved else information
    require(visual.get('opening_information') in {None, 'partial', information, effective},
            'Supplied visual opening_information conflicts with unified opening evidence')
    visual['opening_information'] = effective
    visual['opening_category'] = category
    visual['opening_mode_basis'] = 'unified_generated_opening_evidence'
    if unresolved:
        visual.update(
            opening_information_original=information,
            opening_information_scope='current_unresolved_native_area_observation',
            opening_mode_basis='unresolved_native_area_is_not_a_verified_aperture',
            source_status_preserved=evidence['source_status'],
        )
    return visual
