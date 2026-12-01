"""Assemble an explicitly supplied, independently checked fresh campaign.

Read-only postprocessing: no producer, numerical audit, permit or simulation is
launched. Unavailable evidence is an error, never a waiting target or a pass.
Actual execution requires a separate review of this exact source manifest.
"""
from pathlib import Path
from math import isfinite, sqrt
import argparse
import hashlib
import json

HERE = Path(__file__).resolve().parent
STAGE = HERE.parent
PROJECT = STAGE.parents[1]
SOURCE_SHA = '0261ea9ac9025875a4f7cc73babd4c6c6d3cdc007af76d67f136601c5a7a49af'
FLAT_SHA = 'faabe65e79b07049d56f7b3d2524fa2366bf70db317ead591c119420ad972e60'
ARTIFACT_SHA = '105f960d2ae224a89d4db73eed7f0db67480e87fb847b32bf470fa0ac62e8fbb'
PAIR_CONTRACT_SHA = '3cd7749dbddafd0fb3c303b57465d22f4c5190ec73132298cc7e01af8cc25133'
HISTORICAL_SCOPE_SHA = '491f3c8755a853eec112982baf5b0aa23da8d0b191c7bfce020bf0f1d0e753b6'
REFERENCE = ('B', 'V', 'I')
CONTROLS = ('VM', 'VMI', 'S', 'SM', 'A0', 'P', 'E1', 'E2', 'U', 'UP', 'F1', 'F2')
CASES = set(REFERENCE + CONTROLS)
PRIMARY_CLAIM_CASES = CASES - {'I', 'U', 'VMI'}
STUDY_SCOPE_SHA = '30d52a415777e792e7d4f363cbdbb0e7174c4ac5832236db959fd985e725ba11'
RESOLUTIONS = ('L1_dt2', 'L2_dt2', 'L2_dt4')
PRIMARY = {phase + '_' + resolution for phase in ('ref', 'ctrl') for resolution in RESOLUTIONS}
CLOCK = {'name': 'candidate160', 'initial_startup_s': 800., 'restart_start_s': 18000.,
         'restart_duration_s': 160., 'restart_first_argument_scale': .25,
         'source_jump_smoothed': False}
FRONT_TIMES = (1800, 3600, 7200, 18000, 18360, 21600, 36000, 54000)
FRONT_LEVELS = ('0.9', '0.5', '0.1', '0.01', '0.001')
AGGREGATE_METRICS = ('maximum_relative_L2', 'maximum_relative_inlet_L2',
    'maximum_integral_change', 'maximum_point_difference_over_peak',
    'maximum_primary_history_difference_over_peak')
MUTABLE = {'independent_audit/fresh_primary_status_v1.json',
           'independent_audit/fresh_comparison_status_v1.json',
           'independent_audit/fresh_audit_monitor_own_poll_heartbeat_v1.json'}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def finite(value, label):
    require(type(value) in (int, float) and isfinite(value), 'Finite number required: ' + label)
    return value


def nonnegative_metric(row, key, label):
    require(key in row, 'Missing metric: ' + label + '/' + key)
    value = finite(row[key], label + '/' + key)
    require(value >= 0, 'Negative metric: ' + label + '/' + key)
    return value


def passing(row, label):
    require(row.get('passed') is True, 'Actual passing evidence required: ' + label)


class Evidence:
    """Flatten explicit stage-relative maps, reject conflicts and mutable pins."""
    def __init__(self, stage):
        self.stage = Path(stage).resolve()
        self.files = {}

    def path(self, relative):
        require(isinstance(relative, str) and relative, 'A stage-relative path is required')
        path = (self.stage / relative.replace('\\', '/')).resolve()
        require(path.is_relative_to(self.stage), 'Evidence escaped stage: ' + relative)
        normalized = path.relative_to(self.stage).as_posix()
        require(normalized not in MUTABLE and not path.name.startswith('coordinator_handoff_'),
                'Mutable operational evidence cannot be sealed: ' + normalized)
        return path

    def pin(self, relative, digest):
        path = self.path(relative)
        relative = path.relative_to(self.stage).as_posix()
        require(isinstance(digest, str) and len(digest) == 64 and
                all(c in '0123456789abcdef' for c in digest), 'Invalid SHA256: ' + relative)
        require(relative not in self.files or self.files[relative] == digest,
                'Conflicting immutable pins: ' + relative)
        require(path.is_file() and sha(path) == digest, 'Missing or changed evidence: ' + relative)
        self.files[relative] = digest
        return path

    def ref(self, spec):
        require(isinstance(spec, dict) and set(spec) == {'relative_to_stage', 'sha256'},
                'An exact file reference is required')
        return self.pin(spec['relative_to_stage'], spec['sha256'])

    def mapping(self, mapping, prefix=''):
        require(isinstance(mapping, dict), 'An explicit immutable file map is required')
        for relative, digest in mapping.items():
            self.pin((Path(prefix) / relative).as_posix(), digest)

    def artifact_mapping(self, mapping):
        """The pinned v5 artifact inventory has typed {sha256,bytes} rows."""
        require(isinstance(mapping, dict), 'An explicit artifact source inventory is required')
        for relative, row in mapping.items():
            require(isinstance(row, dict) and set(row) == {'sha256', 'bytes'},
                    'Artifact source row must contain exactly sha256 and bytes: ' + relative)
            require(type(row['bytes']) is int and row['bytes'] >= 0,
                    'Artifact source byte count must be a nonnegative integer: ' + relative)
            path = self.pin(relative, row['sha256'])
            require(path.stat().st_size == row['bytes'], 'Artifact source byte count differs: ' + relative)

    def proof(self, spec, require_passed=True):
        path = self.ref(spec)
        row = read(path)
        if require_passed:
            passing(row, str(path))
        self.mapping(row.get('sealed_files', {}))
        return row


def complete_case_map(row, label):
    require(set(row.get('cases', {})) == CASES, label + ' must cover all 15 actual cases')
    for name, case in row['cases'].items():
        require(type(case.get('passed')) is bool, 'Explicit case verdict required: ' + name)


def case_gate(row, kind):
    """Recheck only the frozen aggregate thresholds already in the proof."""
    require(kind in ('spatial', 'temporal'), 'Unknown case comparison axis')
    limits = (('maximum_relative_L2', .01), ('maximum_integral_change', .02),
              ('maximum_point_difference_over_peak', .02)) if kind == 'spatial' else (
              ('maximum_relative_L2', .002), ('maximum_primary_history_difference_over_peak', .002))
    # Validate the COMPLETE payload first. A failing first threshold must not
    # short-circuit validation of a missing, boolean or nonfinite later metric.
    values = {key: nonnegative_metric(row, key, kind) for key in AGGREGATE_METRICS}
    return all(values[key] < limit for key, limit in limits)


def initial_hydraulic_checks(proof):
    require(proof.get('kind') in ('spatial', 'temporal'), 'Unknown initial comparison axis')
    gauge = nonnegative_metric(proof.get('gauge_pressure', {}), 'maximum_relative_L2', 'initial gauge pressure')
    steady = proof.get('steady_pressure', {})
    regional = nonnegative_metric(steady.get('q_ss_regional', {}), 'relative_L2', 'initial steady pressure')
    discharge = nonnegative_metric(steady, 'maximum_discharge_relative_change', 'initial steady discharge')
    # No short-circuit completeness/type validation of the above three values.
    require(gauge < (.01 if proof['kind'] == 'spatial' else .002), 'Initial transient gauge-pressure gate failed')
    require(regional < .01 and discharge < .02, 'Initial steady hydraulic convergence failed')
    if proof['kind'] == 'temporal':
        require(steady.get('all_fields_bitwise_equal') is True, 'Steady field transport-clock invariance failed')


def nullable_number(row, key, label):
    require(key in row, 'Missing nullable measurement: ' + label + '/' + key)
    value = row[key]
    return None if value is None else finite(value, label + '/' + key)


def nonempty_text(row, key, label):
    require(isinstance(row.get(key), str) and bool(row[key].strip()), 'Missing text: ' + label + '/' + key)


def validate_front_state(row, label):
    """Validate archived metadata shape, allowing absent/multiple crossings."""
    require(isinstance(row, dict), 'Front state map required: ' + label)
    crossings = row.get('midline_fronts', {})
    require(set(crossings) == set(FRONT_LEVELS), 'All five front thresholds required: ' + label)
    for level in FRONT_LEVELS:
        crossing = crossings[level]
        position = nullable_number(crossing, 'position_m', label + '/' + level)
        count = crossing.get('high_to_low_crossing_count')
        require(type(count) is int and count >= 0, 'Nonnegative integer crossing count required: ' + label)
        require((position is None) == (count == 0), 'Absent crossing/count metadata disagree: ' + label)
    width = nullable_number(row, 'midline_transition_width_0p9_to_0p1_m', label)
    low, high = crossings['0.1']['position_m'], crossings['0.9']['position_m']
    expected_width = low - high if low is not None and high is not None else None
    require(width == expected_width, 'Recorded width does not match its crossing metadata: ' + label)
    require('interior_max_c_over_c0' in row, 'Missing interior concentration maximum: ' + label)
    finite(row['interior_max_c_over_c0'], label + '/interior_max_c_over_c0')
    areas = row.get('threshold_area_m2', {})
    require(set(areas) == set(FRONT_LEVELS), 'All five threshold areas required: ' + label)
    for level in FRONT_LEVELS:
        nonnegative_metric(areas, level, label + '/threshold_area_m2')
    nonempty_text(row, 'definition', label)


def validate_indicator_state(row, label):
    """Zero occupied-face support is valid and retains three None statistics."""
    require(isinstance(row, dict), 'Interior-face indicator map required: ' + label)
    for axis in ('x', 'y'):
        stats = row.get(axis, {})
        count = stats.get('face_count')
        require(type(count) is int and count >= 0, 'Nonnegative integer occupied-face count required: ' + label + '/' + axis)
        require({'maximum', 'median', 'p95'} <= set(stats), 'All three occupied-face statistics required: ' + label + '/' + axis)
        if count == 0:
            require(all(stats[key] is None for key in ('maximum', 'median', 'p95')),
                    'Empty occupied-face support must retain absent statistics: ' + label + '/' + axis)
        else:
            for key in ('maximum', 'median', 'p95'):
                nonnegative_metric(stats, key, label + '/' + axis)
    nonempty_text(row, 'scope', label)
    require(row.get('excluded_face_classes') == ['inlet', 'outlet', 'impermeable_y_walls'],
            'Interior indicator excluded-face metadata differs: ' + label)
    cutoff = nonnegative_metric(row, 'plume_cutoff_c_over_c0', label)
    require(cutoff == 1e-4, 'Recorded occupied-plume cutoff differs from its frozen definition')


def validate_front_payload(proof):
    """Require every actual time/threshold/area/width/indicator payload.

    No front-location, width, area or ratio acceptance threshold is introduced.
    Nullable crossings/widths and zero face support remain legitimate metadata.
    """
    fronts, indicators = proof.get('fronts', {}), proof.get('upwind_indicators', {})
    require(set(fronts) == set(indicators) == {'B', 'V'}, 'Actual B/V front and indicator maps required')
    times = {str(t) for t in FRONT_TIMES}
    for name in ('B', 'V'):
        require(set(fronts[name]) == set(indicators[name]) == times, 'All eight actual front/indicator times required: ' + name)
        for time in sorted(times, key=int):
            row, stats = fronts[name][time], indicators[name][time]
            for side in ('production_L2', 'finer_L3'):
                require(side in row and side in stats, 'Both actual grid payloads required: ' + name + '/' + time)
                validate_front_state(row[side], name + '/' + time + '/' + side)
                validate_indicator_state(stats[side], name + '/' + time + '/' + side)
            comparison = row.get('comparison', {})
            locations = comparison.get('fronts', {})
            require(set(locations) == set(FRONT_LEVELS), 'All five front comparisons required: ' + name + '/' + time)
            for level in FRONT_LEVELS:
                location = locations[level]
                coarse = nullable_number(location, 'coarse_position_m', name + '/' + time + '/' + level)
                fine = nullable_number(location, 'fine_position_m', name + '/' + time + '/' + level)
                change = nullable_number(location, 'signed_change_m', name + '/' + time + '/' + level)
                require(coarse == row['production_L2']['midline_fronts'][level]['position_m'] and
                        fine == row['finer_L3']['midline_fronts'][level]['position_m'], 'Front comparison state binding differs')
                require(change == (fine - coarse if coarse is not None and fine is not None else None),
                        'Front comparison signed change differs from its metadata')
            coarse_width = nullable_number(comparison, 'coarse_width_m', name + '/' + time)
            fine_width = nullable_number(comparison, 'fine_width_m', name + '/' + time)
            width_change = nullable_number(comparison, 'signed_width_change_m', name + '/' + time)
            require(coarse_width == row['production_L2']['midline_transition_width_0p9_to_0p1_m'] and
                    fine_width == row['finer_L3']['midline_transition_width_0p9_to_0p1_m'], 'Front width comparison state binding differs')
            require(width_change == (fine_width - coarse_width if coarse_width is not None and fine_width is not None else None),
                    'Signed front width change differs from its metadata')
            nonempty_text(comparison, 'interpretation', name + '/' + time)
    scope = proof.get('scope', {})
    require(scope.get('front_time_s') == list(FRONT_TIMES) and
            scope.get('front_thresholds') == [float(value) for value in FRONT_LEVELS], 'Front time/threshold definition metadata differs')
    require(scope.get('front_refinement_axes') == 'Both x and y globally bisected; no isolated-longitudinal claim' and
            scope.get('upwind_indicator_face_scope') == 'Occupied interior faces only; inlet, outlet and impermeable wall faces excluded',
            'Front diagnostic scope differs from the reviewed plan')


def same_physical_and_clock(runs):
    require(runs, 'Actual comparison runs are required')
    physical = lambda run: {k: v for k, v in run.p.items() if k not in ('dx', 'dy', 'dt')}
    first = runs[0]
    for run in runs:
        require(physical(run) == physical(first) and run.summary['temporal_schedule'] == CLOCK,
                'Physical parameters or candidate160 clock differ across actual runs')


def selected_case_checks(initial_spatial, initial_temporal, finer):
    """Qualify twelve primary cases; retain I/VMI data with explicit limits."""
    complete_case_map(initial_spatial, 'Initial spatial proof')
    complete_case_map(initial_temporal, 'Initial temporal proof')
    required = {name for name in CASES if not initial_spatial['cases'][name]['passed']
                or not initial_temporal['cases'][name]['passed']}
    require(set(finer) == {'I'} and set(finer['I']) == {'spatial'},
            'Only the performed fixed-step I spatial support is permitted')
    spatial, temporal = {}, {}
    for name in sorted(CASES):
        a, b = initial_spatial['cases'][name], initial_temporal['cases'][name]
        require(a['passed'] == case_gate(a, 'spatial'), 'Initial spatial flag/metric mismatch: '+name)
        require(b['passed'] == case_gate(b, 'temporal'), 'Initial temporal flag/metric mismatch: '+name)
        if name in PRIMARY_CLAIM_CASES:
            require(a['passed'] and b['passed'], 'Unresolved primary case: '+name)
            spatial[name] = dict(a, selection='original_primary_L1_to_L2', formal_primary_qualified=True)
            temporal[name] = dict(b, selection='original_primary_L2_dt4_to_dt2', formal_primary_qualified=True)
        elif name == 'I':
            require(b['passed'], 'Supporting I production time check failed')
            own = finer['I']['spatial']
            require(own['case'].get('passed') is True and case_gate(own['case'], 'spatial'),
                    'Supporting I fixed-step spatial check failed')
            spatial[name] = dict(own['case'], selection='supporting_only_fixed_dt_L2_to_L3',
                initial_primary_case=a, own_finer_spatial=own['proof'],
                formal_primary_qualified=False, finest_mesh_time_check_performed=False,
                complete_original_own_finer_protocol=False, production_outcomes_replaced=False)
            temporal[name] = dict(b, selection='supporting_only_production_mesh_time_check',
                formal_primary_qualified=False, finest_mesh_time_check_performed=False)
        else:
            spatial[name] = dict(a, selection='exploratory_original_spatial_flag_retained', formal_primary_qualified=False)
            temporal[name] = dict(b, selection='exploratory_original_temporal_flag_retained', formal_primary_qualified=False)
    return {'passed': True, 'scope_cases': sorted(PRIMARY_CLAIM_CASES), 'cases': spatial,
            'initial_cases': initial_spatial['cases']}, {
            'passed': True, 'scope_cases': sorted(PRIMARY_CLAIM_CASES), 'cases': temporal,
            'initial_cases': initial_temporal['cases']}, sorted(required)



def normalize_prefixes(proofs, primary):
    require(set(proofs) == set(RESOLUTIONS), 'All three actual prefix proofs are required')
    paths = {row['directory']: key for key, row in primary.items()}
    result = {}
    for resolution, proof in proofs.items():
        passing(proof, 'prefix/' + resolution)
        pairs = proof.get('pairs', {})
        require(set(pairs) == {'U_equals_B_at5h', 'UP_equals_P_at5h'}, 'Both washout prefixes required')
        for key, row in pairs.items():
            passing(row, 'prefix/' + key)
            require(row.get('same_source_clock_backend') is True and row.get('prefix_time_s') == 18000.,
                    'Prefix source/clock/backend or cutoff differs')
            changed, reference = ('U', 'B') if key.startswith('U_equals') else ('UP', 'P')
            require((row.get('changed_case'), row.get('reference_case')) == (changed, reference),
                    'Prefix case identity differs')
            rr, cr = paths.get(row.get('reference_run')), paths.get(row.get('control_run'))
            expected_reference = ('ref_' if reference == 'B' else 'ctrl_') + resolution
            require(rr == expected_reference and cr == 'ctrl_' + resolution, 'Prefix run configuration differs')
            require(row.get('checks') and all(value is True for value in row['checks'].values()),
                    'Prefix contains a failed saved-state or compact-certificate check')
            result[resolution + '__' + key] = dict(row, reference_run=rr, control_run=cr, control_case=changed,
                raw_reference_run=row['reference_run'], raw_control_run=row['control_run'])
    return result


def bind_comparison(proof, coarse, fine, names, kind):
    passing(proof, kind + '/own-finer')
    require(proof.get('source_manifest_sha256') == SOURCE_SHA, 'Finer proof source differs')
    require(proof.get('method_id') == 'adi_kinetic_extension_v1', 'Finer method differs')
    require(proof.get('kind') in (('spatial', 'spatial_front') if kind == 'spatial' else ('temporal', 'temporal_I')),
            'Finer report axis label differs')
    require(proof.get('coarse_run_relative_to_stage') == coarse.path.relative_to(STAGE).as_posix() and
            proof.get('fine_run_relative_to_stage') == fine.path.relative_to(STAGE).as_posix(),
            'Finer proof does not bind its actual specified runs')
    require(proof.get('criteria') and all(type(v) is bool and v for v in proof['criteria'].values()),
            'Finer comparison criteria failed')
    require(proof.get('artifact_refinement', {}).get('passed') is True, 'Finer artifact refinement failed')
    require(set(names) <= set(proof.get('cases', {})), 'Finer proof omits a required case')
    physical = lambda run: {k: v for k, v in run.p.items() if k not in ('dx', 'dy', 'dt')}
    require(physical(coarse) == physical(fine), 'Finer physical parameters differ')
    for key in ('threads', 'blas_threads', 'executable', 'packages'):
        require(coarse.summary['runtime'][key] == fine.summary['runtime'][key],
                'Own-finer comparison execution backend differs: ' + key)
    if kind == 'spatial':
        require(coarse.level < fine.level and coarse.p['dt'] == fine.p['dt'], 'Wrong finer spatial axis')
    else:
        require(coarse.level == fine.level and coarse.p['dt'] > fine.p['dt'], 'Wrong finer temporal axis')
    for name in names:
        require(name in coarse.runmap and name in fine.runmap, 'Own-case support cannot use another case')
        require(proof['cases'][name].get('passed') is True and case_gate(proof['cases'][name], kind),
                'Finer case metrics do not pass the unchanged gates: ' + name)


def actual_run(evidence, spec, logical=None):
    from fresh_comparison_tools_v1 import FreshRun
    audit = evidence.proof(spec['audit'])
    require(audit.get('full15h_result') is True and audit.get('source_manifest_sha256') == SOURCE_SHA,
            'An actual full-duration fresh run audit is required')
    require(all(audit.get(k) is True for k in ('all_call_domain_and_completion_passed',
            'raw_physical_mass_passed', 'artifact_caps_passed')), 'Independent run gates failed')
    folder = audit['run_relative_to_stage']
    evidence.mapping(audit['source_hashes'], folder)
    closed_path = evidence.ref(spec['controller_closed'])
    closed = read(closed_path)
    require(type(closed.get('exit_code')) is int and closed['exit_code'] == 0, 'Owned controller did not close zero')
    require(closed_path.relative_to(STAGE).as_posix() in audit['sealed_files'], 'Closed receipt not in actual audit seals')
    run = FreshRun(evidence.ref(spec['audit']))
    require(run.summary.get('all_call_guards_passed') is True and run.summary['parameters']['duration'] == 54000.,
            'Partial or guarded-failure producer result')
    require(run.summary['temporal_schedule'] == CLOCK, 'Actual candidate160 clock differs')
    expected_complete = set(run.runmap) == set(REFERENCE if run.summary['phase'] == 'reference' else CONTROLS)
    require(run.summary.get('complete_phase_case_set') is expected_complete,
            'Auxiliary subset/complete-phase scope is mislabeled')
    if logical:
        phase, resolution = logical.split('_', 1)
        level = int(resolution[1])
        dt = float(resolution[-1])
        wanted = set(REFERENCE if phase == 'ref' else CONTROLS)
        require(run.summary['phase'] == ('reference' if phase == 'ref' else 'controls') and
                run.level == level and run.p['dt'] == dt and set(run.runmap) == wanted,
                'Primary case/grid/step/phase mismatch: ' + logical)
        require(run.summary.get('complete_phase_case_set') is True, 'Incomplete primary phase case set')
    return run, audit


def historical_comparison(evidence, spec, production):
    """Measured archival comparison, with identical actual L2 geometry only."""
    import numpy as np
    from comparison_tools import observation_grid
    scope_path = evidence.pin('design_notes/historical_BV_comparison_scope_v1.json', HISTORICAL_SCOPE_SHA)
    scope = read(scope_path)
    require(scope['material_classification']['field_relative_L2_strictly_above'] == .01 and
            scope['material_classification']['absolute_relative_final_inventory_strictly_above'] == .02,
            'Historical reporting classification changed')
    archive_folder = evidence.path('runs/reference_L2_dt2')
    archive_summary_path = evidence.ref(spec['summary'])
    require(archive_summary_path == archive_folder / 'summary.json', 'Wrong declared historical candidate')
    archive = read(archive_summary_path)
    fresh = production.summary
    require(archive['parameters'] == fresh['parameters'] and archive['level'] == fresh['level'] == 2,
            'Historical model parameters are not directly comparable')
    require(archive['parameters']['duration'] == 54000., 'Wrong archived endpoint')
    source_folder = evidence.path(archive['source_directory_relative_to_stage'])
    for relative, digest in archive['source_hashes'].items():
        evidence.pin((source_folder.relative_to(STAGE) / relative).as_posix(), digest)
    require(set(spec['snapshots']) == set(spec['histories']) == {'B', 'V'}, 'Both archival B/V inputs are required')
    fresh_files = dict(production.seals)
    archive_files = {archive_summary_path.relative_to(STAGE).as_posix(): sha(archive_summary_path)}
    archive_files.update({(source_folder.relative_to(STAGE) / k).as_posix(): v
                          for k, v in archive['source_hashes'].items()})
    rows, material = {}, False
    for name in ('B', 'V'):
        snapshot_path = evidence.ref(spec['snapshots'][name])
        history_path = evidence.ref(spec['histories'][name])
        require(snapshot_path == archive_folder / (name + '_snapshots.npz') and
                history_path == archive_folder / (name + '_history.csv'), 'Wrong archival case files')
        history = np.atleast_1d(np.genfromtxt(history_path, delimiter=',', names=True))
        require(history['time_s'][0] == 0. and history['time_s'][-1] == 54000. and
                np.all(np.diff(history['time_s']) > 0), 'Archived history is not a full ordered 15 h record')
        require(float(history['inventory'][-1]) == archive['cases'][name]['inventory'],
                'Archival native final inventory does not match its history')
        with np.load(snapshot_path) as old, production.snapshot(name) as new:
            for key in ('x', 'y', 'volume_x', 'volume_y', 'inlet_fraction'):
                require(old[key].dtype == new[key].dtype and old[key].shape == new[key].shape and
                        old[key].tobytes() == new[key].tobytes(), 'Archival/fresh actual geometry differs: ' + key)
            chosen, _, _, weight = observation_grid(old)
            old_c, new_c = old['54000_c'][chosen], new['54000_c'][chosen]
            require(np.isfinite(old_c).all() and np.isfinite(new_c).all(), 'Nonfinite archival/fresh field')
            denominator = float(np.sum(weight * old_c ** 2))
            require(denominator > 0, 'Zero archival field norm cannot define relative comparison')
            field = sqrt(float(np.sum(weight * (new_c - old_c) ** 2)) / denominator)
        original_inventory = finite(archive['cases'][name]['inventory'], 'archival inventory')
        require(original_inventory != 0, 'Zero archival inventory cannot define signed relative comparison')
        inventory = (fresh['cases'][name]['inventory'] - original_inventory) / abs(original_inventory)
        finite(inventory, 'relative archival inventory difference')
        finite(field, 'relative archival field difference')
        archive_files[snapshot_path.relative_to(STAGE).as_posix()] = sha(snapshot_path)
        archive_files[history_path.relative_to(STAGE).as_posix()] = sha(history_path)
        def identity(summary, source_id, files):
            return {'source_id': source_id, 'grid_id': {'level': summary['level'], 'mesh_nodes': summary['mesh_nodes'],
                'parameters_dx': summary['parameters']['dx'], 'parameters_dy': summary['parameters']['dy']},
                'clock_id': summary['temporal_schedule'], 'backend_id': summary['runtime'],
                'physical_parameters_id': summary['parameters'], 'time_s': 54000., 'files': dict(files)}
        rows[name] = {'comparable': True, 'relative_final_inventory_difference': inventory,
            'relative_final_dissolved_field_L2_difference': field,
            'joint_method_clock_differences': {'source': 'Fresh signed kinetic extension versus archival coupled callbacks',
                'fresh_clock': fresh['temporal_schedule'], 'archive_clock': archive['temporal_schedule'],
                'pure_method_error_isolated': False},
            'fresh': identity(fresh, SOURCE_SHA, fresh_files),
            'archive': identity(archive, archive['source_hashes'], archive_files)}
        material = material or field > .01 or abs(inventory) > .02
    evidence.mapping(archive_files)
    return {'scope': 'archival_numerical_comparison_only', 'material_discrepancy': bool(material), 'cases': rows,
        'dissolved_field_support': {'x_interval_m': [0., 4.], 'weighting': 'cell_volume', 'norm_denominator': 'archival_field'},
        'historical_coupled_results_recertified': False,
        'interpretation': 'Joint source/clock comparison; small differences cannot certify historical callback completion.'}


def verify_review(evidence, review_spec):
    manifest_path = HERE / 'scoped_campaign_assembler_source_manifest_v2.json'
    manifest = read(manifest_path)
    evidence.pin(manifest_path.relative_to(STAGE).as_posix(), sha(manifest_path))
    evidence.mapping(manifest['files'])
    review = evidence.proof(review_spec, require_passed=False)
    require(review.get('root_source_review_passed') is True and
            review.get('assembler_source_manifest_sha256') == sha(manifest_path) and
            review.get('no_numerical_execution_authorized') is True,
            'Separate root review of this exact scoped assembler is required')
    require(all(review['sealed_files'].get(k) == v for k, v in manifest['files'].items()),
            'Assembler root source review omits a source file')


def assemble(manifest_path, output_path, review_spec):
    # No data library is imported until the exact source review passes.
    evidence = Evidence(STAGE)
    verify_review(evidence, review_spec)
    manifest_path, output_path = Path(manifest_path).resolve(), Path(output_path).resolve()
    require(manifest_path.is_relative_to(STAGE) and output_path.is_relative_to(HERE), 'New in-stage input/output paths required')
    require(not output_path.exists(), 'Accepted report output already exists')
    partial = output_path.with_name(output_path.stem + '.unaccepted_partial.json')
    require(not partial.exists(), 'Prior incomplete assembly must be preserved for review')
    evidence.pin(manifest_path.relative_to(STAGE).as_posix(), sha(manifest_path))
    spec = read(manifest_path)
    require(spec.get('schema') == 'scoped_step3_report_inputs_v2', 'Wrong explicit assembler input schema')
    require(set(spec['primary_runs']) == PRIMARY, 'Exactly six primary groups are required')
    scope_path = evidence.ref(spec['study_scope'])
    require(sha(scope_path) == STUDY_SCOPE_SHA, 'User-selected study scope changed')
    study_scope = read(scope_path)
    require(set(study_scope['primary_verified_candidates']) == PRIMARY_CLAIM_CASES and study_scope['supporting_with_limited_verification'] == ['I'] and study_scope['exploratory_only'] == ['U','VMI'], 'Incorrect scope roles')
    source_path = evidence.ref(spec['source_manifest'])
    require(sha(source_path) == SOURCE_SHA, 'Scientific source manifest differs')
    source = read(source_path)
    evidence.mapping(source['source_files'], source_path.parent.relative_to(STAGE).as_posix())
    flat_path = evidence.ref(spec['metadata_inventory'])
    require(sha(flat_path) == FLAT_SHA, 'Current 174-file metadata evidence inventory differs')
    flat = read(flat_path)
    require(len(flat['files']) == 174, 'Complete prepared metadata inventory required')
    evidence.mapping(flat['files'])
    artifact_path = evidence.ref(spec['artifact_support_manifest'])
    require(sha(artifact_path) == ARTIFACT_SHA, 'Current artifact adapter source manifest differs')
    evidence.artifact_mapping(read(artifact_path)['files'])
    scoped_artifact_path = evidence.ref(spec['scoped_artifact_manifest'])
    scoped_artifact = read(scoped_artifact_path)
    evidence.mapping(scoped_artifact['files'])
    scoped_review = evidence.proof(spec['scoped_artifact_review'], require_passed=False)
    require(scoped_review.get('root_source_review_passed') is True and scoped_review.get('artifact_manifest_sha256') == sha(scoped_artifact_path), 'Scoped manuscript consumer source review required')
    artifact_review = evidence.proof(spec['artifact_support_review'], require_passed=False)
    require(artifact_review.get('documentation_review_passed') is True and
            artifact_review.get('current_manifest_sha256') == ARTIFACT_SHA, 'Current artifact source review is missing')
    evidence.pin('design_notes/fresh_paired_response_report_contract_v1.json', PAIR_CONTRACT_SHA)
    for row in spec.get('extra_flat_evidence', []):
        path = evidence.ref(row['reference'])
        evidence.mapping(read(path)[row['map_key']])
    qualifications = {}
    require(set(spec['qualifications']) == {'synthetic_reactive', 'startup'}, 'Both method qualifications required')
    for name, reference in spec['qualifications'].items():
        proof = evidence.proof(reference, require_passed=False)
        if name == 'synthetic_reactive':
            require(proof.get('synthetic_method_benchmark_qualified') is True and
                    proof.get('all_twelve_reactive_gates_passed') is True and proof.get('criteria') and
                    all(type(v) is bool and v for v in proof['criteria'].values()), 'Synthetic method qualification failed')
        else:
            passing(proof, 'startup')
            require(proof.get('full15h_result') is False and proof.get('accepted_end_time_s') == 1600. and
                    set(proof.get('cases', {})) == set(REFERENCE) and proof.get('source_manifest_sha256') == SOURCE_SHA and
                    all(proof.get(k) is True for k in ('all_call_domain_and_completion_passed',
                        'raw_physical_mass_passed', 'artifact_caps_passed')), 'Actual model startup qualification failed')
        qualifications[name] = dict(reference, passed=True)
    from fresh_comparison_tools_v1 import FreshDataset, pairing_record, paired_direction_assessment
    runs, audits, primary = {}, {}, {}
    for logical in sorted(PRIMARY):
        run, audit = actual_run(evidence, spec['primary_runs'][logical], logical)
        runs[logical], audits[logical] = run, audit
        primary[logical] = {'directory': run.path.relative_to(STAGE).as_posix(),
            'purpose': 'Declared fresh primary ' + logical, 'phase': run.summary['phase'],
            'cases': list(run.summary['cases']), 'level': run.level, 'dt_s': run.p['dt'],
            'source_manifest_sha256': SOURCE_SHA, 'clock_profile': 'candidate160'}
    datasets = {name: FreshDataset(runs['ref_' + name], runs['ctrl_' + name]) for name in RESOLUTIONS}
    same_physical_and_clock(list(runs.values()))
    initial_space = evidence.proof(spec['initial_spatial'], require_passed=False)
    initial_time = evidence.proof(spec['initial_temporal'], require_passed=False)
    complete_case_map(initial_space, 'Initial spatial')
    complete_case_map(initial_time, 'Initial temporal')
    require(initial_space.get('kind') == 'spatial' and initial_time.get('kind') == 'temporal', 'Comparison axes differ')
    for proof, coarse_id, fine_id in ((initial_space, 'L1_dt2', 'L2_dt2'), (initial_time, 'L2_dt4', 'L2_dt2')):
        require(proof.get('source_manifest_sha256') == SOURCE_SHA, 'Initial comparison source differs')
        for side, resolution in (('coarse', coarse_id), ('fine', fine_id)):
            require(proof.get(side + '_reference_run') == primary['ref_' + resolution]['directory'] and
                    proof.get(side + '_controls_run') == primary['ctrl_' + resolution]['directory'], 'Initial comparison run binding differs')
        initial_hydraulic_checks(proof)
        artifact_cases = proof.get('artifact_refinement', {}).get('cases', {})
        require(set(artifact_cases) == CASES and all(artifact_cases[name].get('passed') is True for name in PRIMARY_CLAIM_CASES), 'Primary artifact refinement failed')
    prefix_proofs = {key: evidence.proof(value) for key, value in spec['prefix_checks'].items()}
    prefixes = normalize_prefixes(prefix_proofs, primary)
    require(set(spec['controlled_accounting']) == set(RESOLUTIONS), 'All three actual accounting proofs required')
    accounting = {}
    for key, reference in spec['controlled_accounting'].items():
        proof = evidence.proof(reference)
        require(proof.get('comparison') == key and set(proof.get('cases', {})) == CASES and
                proof.get('water_background_source_independence_verified') is True and
                proof.get('physical_signed_aqueous_loss_retained') is True, 'Accounting proof scope differs')
        # Bind every canonical primary summary; another configuration cannot substitute.
        for phase in ('ref', 'ctrl'):
            relative = primary[phase + '_' + key]['directory'] + '/summary.json'
            require(proof['sealed_files'].get(relative) == evidence.files[relative], 'Accounting summary binding differs')
        accounting[key] = proof
    pair_records = {key: pairing_record(value, 'Declared primary ' + key, True) for key, value in datasets.items()}
    auxiliary = {}
    require(isinstance(spec['auxiliary_runs'], list), 'Explicit auxiliary inventory required')
    for row in spec['auxiliary_runs']:
        key = row['id']
        require(key not in pair_records and key not in runs, 'Duplicate actual comparison ID')
        run, audit = actual_run(evidence, row)
        same_physical_and_clock([runs['ref_L2_dt2'], run])
        runs[key], audits[key] = run, audit
        require(not set(row.get('finer_verification_for', [])) & {'I', 'U', 'VMI'}, 'Incomplete I/VMI evidence cannot be designated fully qualified own-finer support')
        reports = [evidence.proof(item) for item in row['qualification_reports']]
        require(reports, 'An auxiliary run audit alone cannot qualify a comparison')
        require(all(report.get('source_manifest_sha256') == SOURCE_SHA for report in reports), 'Auxiliary qualification source differs')
        require(all(run.path.relative_to(STAGE).as_posix() in (report.get('coarse_run_relative_to_stage'),
                report.get('fine_run_relative_to_stage')) for report in reports), 'Auxiliary qualification is not bound to its run')
        coverage = set()
        for report in reports:
            require(report.get('criteria') and all(type(v) is bool and v for v in report['criteria'].values()) and
                    report.get('artifact_refinement', {}).get('passed') is True, 'Auxiliary comparison qualification is incomplete')
            kind = 'spatial' if report.get('kind') in ('spatial', 'spatial_front') else 'temporal' if report.get('kind') in ('temporal', 'temporal_I') else None
            require(kind is not None, 'Unknown actual auxiliary qualification axis')
            coverage.update(name for name, case in report['cases'].items()
                            if case.get('passed') is True and case_gate(case, kind))
        require(set(run.runmap) <= coverage, 'Auxiliary comparison includes a case with no actual qualification')
        pair_records[key] = pairing_record(run, row['purpose'], True,
            finer_verification_for=row.get('finer_verification_for', []), is_finer_comparison=True)
        auxiliary[key] = {'passed': True, 'purpose': row['purpose'], 'source_manifest_sha256': SOURCE_SHA,
            'clock_profile': 'candidate160', 'cases': sorted(run.runmap), 'files': dict(run.seals)}
        for reference, report in zip(row['qualification_reports'], reports):
            auxiliary[key]['files'][reference['relative_to_stage']] = reference['sha256']
            auxiliary[key]['files'].update(report['sealed_files'])
    # Unqualified actual candidates remain visible, but never contribute an
    # estimate. The supplied metadata must be tied to its actual saved summary.
    for row in spec.get('unqualified_pair_candidates', []):
        from types import SimpleNamespace
        key = row['id']
        require(key not in pair_records and bool(row.get('reason')), 'Unqualified candidate needs a unique ID and reason')
        summary_path = evidence.ref(row['summary'])
        summary = read(summary_path)
        evidence.mapping(row['files'])
        require(row['files'].get(summary_path.relative_to(STAGE).as_posix()) == sha(summary_path),
                'Unqualified actual summary is not included in its explicit file map')
        cases = sorted(summary['cases'])
        require(cases and set(cases) <= CASES, 'Wrong unqualified candidate case inventory')
        pair_records[key] = {'dataset': SimpleNamespace(runmap={name: None for name in cases}),
            'purpose': row['purpose'], 'qualified': False, 'reason': row['reason'],
            'grid_id': row['grid_id'], 'level': summary['level'], 'dt_s': summary['parameters']['dt'],
            'clock_profile': summary['temporal_schedule']['name'],
            'source_manifest_sha256': summary['source_manifest_sha256'], 'cases': cases, 'files': row['files']}
    finer = {}
    require(isinstance(spec['own_finer'], dict), 'Explicit own-finer failed-case inventory required')
    for name, row in spec['own_finer'].items():
        require(name in CASES and set(row) <= {'spatial', 'own_finer_temporal', 'production_temporal'},
                'Invalid own-finer case/evidence purpose')
        finer[name] = {}
        for purpose, item in row.items():
            kind = 'spatial' if purpose == 'spatial' else 'temporal'
            coarse, fine = runs[item['coarse_id']], runs[item['fine_id']]
            proof = evidence.proof(item['report'])
            bind_comparison(proof, coarse, fine, (name,), kind)
            primary_path = runs[('ref_' if name in REFERENCE else 'ctrl_') + 'L2_dt2'].path
            if kind == 'spatial':
                require(coarse.path == primary_path and coarse.level == 2 and coarse.p['dt'] == 2.,
                        'Own spatial verification must start with unchanged production')
                require(name == 'I' and purpose == 'spatial', 'Only supporting I spatial evidence is in this narrowed scope')
                require(name not in pair_records[item['fine_id']].get('finer_verification_for', []), 'Missing finest-time test cannot be represented as complete own-finer evidence')
            if purpose == 'production_temporal':
                require(coarse.path == primary_path and coarse.level == 2 and coarse.p['dt'] == 2.,
                        'Direct production temporal support must start with unchanged production')
            finer[name][purpose] = {'case': proof['cases'][name], 'proof': item['report'],
                'verifies_primary_production': coarse.path == primary_path}
        if 'own_finer_temporal' in row:
            require('spatial' in row, 'Own-finer temporal purpose needs its actual own spatial evidence')
            space_fine = runs[row['spatial']['fine_id']]
            time_fine = runs[row['own_finer_temporal']['fine_id']]
            require(space_fine.path == time_fine.path, 'Own finer time proof must qualify the actual finer spatial state')
    spatial, temporal, required = selected_case_checks(initial_space, initial_time, finer)
    front = spec['front_evidence']
    front_proof = evidence.proof(front['report'])
    bind_comparison(front_proof, runs[front['coarse_id']], runs[front['fine_id']], ('B', 'V'), 'spatial')
    require(front['coarse_id'] == 'ref_L2_dt2', 'Front diagnostics must start with actual production')
    validate_front_payload(front_proof)
    # The already reviewed helper reconstructs ALL eligible comparison IDs and
    # all same-axis edges; an auxiliary I-only run never supplies a VMI partner.
    paired = paired_direction_assessment(pair_records, required, production_id='L2_dt2')
    historical = historical_comparison(evidence, spec['historical_BV'], runs['ref_L2_dt2'])
    original_manifest = evidence.path('originals_sha256.json')
    evidence.pin('originals_sha256.json', sha(original_manifest))
    originals = read(original_manifest)
    require(len(originals) == 235, 'Complete 235-file original-preservation manifest required')
    for relative, digest in originals.items():
        path = (PROJECT / relative).resolve()
        require(path.is_relative_to(PROJECT) and path.is_file() and sha(path) == digest,
                'Protected original missing or changed: ' + relative)
    hydraulic = {}
    for key, dataset in datasets.items():
        q = dataset.case('B')
        require(q['water_in'] > 0, 'Positive actual water input required')
        hydraulic[key] = {'L1_defect_over_water_input': q['hydraulic_L1_defect'] / q['water_in'],
            'signed_defect_over_water_input': q['hydraulic_signed_defect'] / q['water_in']}
    require(hydraulic['L2_dt2']['L1_defect_over_water_input'] <=
            hydraulic['L2_dt4']['L1_defect_over_water_input'] + 1e-12,
            'Prespecified transient hydraulic compatibility refinement failed')
    criteria = {name: True for name in ('six_primary_groups_full_duration_independently_checked',
        'actual_source_clock_and_reference_control_identity', 'synthetic_and_actual_startup_qualified',
        'all12_primary_case_spatial_and_temporal_gates', 'initial_failed_flags_retained',
        'all_raw_artifact_caps_and_primary_scope_refinement', 'all_three_same_configuration_prefixes',
        'all_three_controlled_accounting_checks', 'actual_BV_next_level_front_diagnostics',
        'all_available_paired_assessment_complete_not_all_directions_resolved',
        'actual_measured_archival_BV_comparison', 'transient_hydraulic_compatibility_refinement',
        'all235_original_files_preserved')}
    # Rehash every flattened seal immediately before writing any accepted file.
    evidence.mapping(dict(evidence.files))
    report = {'schema_version': 'step3_adi_kinetic_extension_scoped_v2', 'method_id': 'adi_kinetic_extension_v1',
        'source_version': 2, 'accepted': True, 'criteria': criteria,
        'accepted_scope': 'core12_supporting_I_exploratory_U_VMI',
        'accepted_complete_original_campaign': False, 'study_scope': spec['study_scope'],
        'verification_roles': {'primary': sorted(PRIMARY_CLAIM_CASES), 'supporting': ['I'], 'exploratory': ['U','VMI'], 'I_finest_mesh_time_check_performed': False},
        'scope_change_was_posthoc_and_user_selected': True,
        'source_manifest': spec['source_manifest'], 'qualifications': qualifications,
        'primary_runs': primary, 'run_audits': {key: audits[key] for key in PRIMARY},
        'production_spatial_verification': spatial, 'temporal_verification': temporal,
        'initial_spatial_verification': initial_space, 'initial_temporal_verification': initial_time,
        'artifact_refinement': {'passed': True, 'initial_spatial': initial_space['artifact_refinement'],
            'initial_temporal': initial_time['artifact_refinement'],
            'own_finer_proofs': {name: {kind: item['proof'] for kind, item in row.items()} for name, row in finer.items()}},
        'same_configuration_prefix_checks': prefixes, 'controlled_accounting': accounting,
        'auxiliary_evidence': auxiliary, 'historical_provenance': {},
        'paired_response_verification': paired, 'historical_BV_comparison': historical,
        'targeted_front_refinement': front_proof, 'hydraulic_compatibility_refinement': hydraulic,
        'originals_preservation': {'passed': True, 'checked_files': len(originals), 'manifest_sha256': sha(original_manifest)},
        'sealed_files': evidence.files,
        'scope': 'Scoped numerical evidence for twelve primary candidates, I as supporting evidence without finest-mesh time refinement, and U/VMI as exploratory. Original all15 flags and data remain. Original complete own-finer protocol not satisfied for I/U/VMI; no physical validation, tensor, continuum error, reviewer-response completion or repository release is claimed.'}
    # Serialize before creating any result file. Exclusive partial creation and
    # Windows rename preserve existing outputs and incomplete failure evidence.
    payload = json.dumps(report, indent=2, allow_nan=False) + '\n'
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with partial.open('x', encoding='utf-8') as stream:
        stream.write(payload)
    require(not output_path.exists(), 'Accepted output appeared during assembly; no overwrite')
    partial.rename(output_path)
    return {'accepted': True, 'output': str(output_path), 'sha256': sha(output_path),
            'required_finer_cases': required, 'sealed_files': len(evidence.files)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--source-review', required=True)
    parser.add_argument('--source-review-sha256', required=True)
    args = parser.parse_args()
    review_path = Path(args.source_review).resolve()
    require(review_path.is_relative_to(STAGE), 'Assembler source review must be stage relative')
    print(json.dumps(assemble(args.manifest, args.output, {
        'relative_to_stage': review_path.relative_to(STAGE).as_posix(),
        'sha256': args.source_review_sha256}), indent=2))


if __name__ == '__main__':
    main()
