"""Read-only augmentation of the saved primary directional contrast.

One observational unit per participant; fixed-pool computational subsamples are
kept separate from the exploratory participant-level confidence interval.
No new hypothesis test, tracking run, exclusion, or primary-analysis mutation.
"""
from pathlib import Path
import csv
import hashlib
import json
from datetime import datetime, timezone
import numpy as np
from scipy.stats import t

ROOT = Path('/path/to/analysis')
OUT = Path(__file__).resolve().parent
PRIMARY = ROOT / 'synthesis_five_participants_2026-11-30/primary_fixed_maximum.csv'
BRANCHES = ['targeted_gmwmi_250k_2026-11-28', 'targeted_gmwmi_250k_additional_2026-11-28']
SOURCES = [PRIMARY]
for branch in BRANCHES:
    SOURCES += [ROOT / branch / 'comparison_primary' / name for name in
                ['matched_subsampling_draws.csv', 'repeat_comparison_summary.json']]
SOURCES += [ROOT / BRANCHES[0] / 'scripts/compare_repeats.py']

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def dump(name, data):
    (OUT / name).write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + '\n')

def read_csv(path):
    with path.open() as f:
        return list(csv.DictReader(f))

def write_csv(name, rows):
    with (OUT / name).open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

before = {str(p): sha(p) for p in SOURCES}
primary = read_csv(PRIMARY)
assert len(primary) == 5
assert {r['subject'] for r in primary} == {'7T_s003', '7T_s017', '7T_s026', '7T_s029', '7T_s030'}
assert {r['phase'] for r in primary} == {'anatomical_qc'}
assert {r['estimator'] for r in primary} == {'primary_independent_fixed_maximum_subsamples'}
draw_rows = []
for branch in BRANCHES:
    path = ROOT / branch / 'comparison_primary/matched_subsampling_draws.csv'
    recorded = json.loads((path.parent / 'repeat_comparison_summary.json').read_text())
    assert recorded['output_sha256'][str(path)] == sha(path)
    draw_rows.extend(dict(row, source_csv=str(path)) for row in read_csv(path))
assert len(draw_rows) == 1000
participants, derived_draws = [], []
checks = []
for row in primary:
    subject = row['subject']
    draws = sorted((d for d in draw_rows if d['subject'] == subject), key=lambda d: int(d['draw']))
    assert len(draws) == 200 and [int(d['draw']) for d in draws] == list(range(200))
    assert {d['phase'] for d in draws} == {'anatomical_qc'}
    m = int(row['matched_paths_per_pool'])
    assert {int(d['matched_paths_per_run']) for d in draws} == {m}
    batch_means = [float(row[f'contrast_repeat{i}_mean_pp']) for i in [1, 2]]
    for i in [1, 2]:
        calc = (float(row[f'PT_MFG_coverage_repeat{i}_mean_pct'])
                - float(row[f'PT_IFG_coverage_repeat{i}_mean_pct'])
                - float(row[f'PP_MFG_coverage_repeat{i}_mean_pct'])
                + float(row[f'PP_IFG_coverage_repeat{i}_mean_pct']))
        assert abs(calc - batch_means[i-1]) < 1e-12
    values = []
    for draw in draws:
        batch_values = []
        for i in [1, 2]:
            v = 100 * float(draw[f'repeat{i}_PT_minus_PP_dorsal_ventral_contrast'])
            calc = 100 * (float(draw[f'repeat{i}_PT_dorsal']) - float(draw[f'repeat{i}_PT_ventral'])
                          - float(draw[f'repeat{i}_PP_dorsal']) + float(draw[f'repeat{i}_PP_ventral']))
            assert abs(v - calc) < 1e-12
            batch_values.append(v)
        averaged = float(np.mean(batch_values))
        values.append(averaged)
        derived_draws.append({'subject': subject, 'session': row['session'], 'draw': int(draw['draw']),
                              'matched_paths_per_pool': m, 'batch1_contrast_pp': batch_values[0],
                              'batch2_contrast_pp': batch_values[1], 'mean_of_batches_contrast_pp': averaged,
                              'source_csv': draw['source_csv']})
    point = float(np.mean(batch_means))
    assert abs(point - np.mean(values)) < 1e-12
    for i in [1, 2]:
        batch = [100 * float(d[f'repeat{i}_PT_minus_PP_dorsal_ventral_contrast']) for d in draws]
        assert abs(np.mean(batch) - batch_means[i-1]) < 1e-12
        for p, field in [(.025, 'p2_5'), (.975, 'p97_5')]:
            assert abs(np.quantile(batch, p, method='linear') - float(row[f'contrast_repeat{i}_computational_{field}_pp'])) < 1e-12
    lo, hi = np.quantile(values, [.025, .975], method='linear')
    participants.append({'subject': subject, 'label': subject.replace('7T_s','S'), 'session': row['session'],
                         'matched_paths_per_pool': m, 'batch1_mean_pp': batch_means[0], 'batch2_mean_pp': batch_means[1],
                         'contrast_pp': point, 'conditional_subsample_p2_5_pp': float(lo),
                         'conditional_subsample_p97_5_pp': float(hi), 'saved_subsample_draws': 200,
                         'processing_caveat': row['processing_caveat']})
    checks.append({'subject': subject, '200_unique_draws': True, 'same_phase_and_pool_count': True,
                   'contrast_formula_matches_every_draw': True, 'point_matches_saved_primary': True,
                   'batch_quantiles_match_saved_primary': True})

x = np.array([p['contrast_pp'] for p in participants])
n = len(x)
sd, se, critical = float(x.std(ddof=1)), float(x.std(ddof=1) / np.sqrt(n)), float(t.ppf(.975, n-1))
mean = float(x.mean())
estimate = {'n_independent_observational_units': n, 'unit': 'participant', 'confidence_level': .95,
            'mean_contrast_pp': mean, 'sample_sd_pp': sd, 'standard_error_pp': se,
            'median_contrast_pp': float(np.median(x)), 'minimum_pp': float(x.min()), 'maximum_pp': float(x.max()),
            'degrees_of_freedom': n-1, 't_critical': critical,
            'ci_lower_pp': mean-critical*se, 'ci_upper_pp': mean+critical*se,
            'interval_label': 'Exploratory 95% model-based CI for the mean participant contrast',
            'formula': 'mean(C_i) ± t(0.975, 4) × sample_SD(C_i)/sqrt(5)',
            'estimand': 'Mean of this pipeline-defined within-person directional contrast in a hypothetical exchangeable population of comparable participants; not uncertainty about the observed five-person arithmetic mean.',
            'assumptions': ['Independent participants; independence not established by computational repeats.',
                            'Participant contrasts modeled as exchangeable with an approximately normal distribution.',
                            'Pipeline-specific estimates treated as the observed participant outcomes.'],
            'limits': ['Five available participants form a convenience sample; population representativeness is not established.',
                       'n=5 gives little information about the contrast distribution; no normality test can validate the assumption here.',
                       'Historical processing branches differ, particularly S017; this is not a harmonized processing cohort.',
                       'Does not propagate acquisition, segmentation, registration, ROI, FOD-model, or tractography bias.',
                       'Count-matching sample size differs among participants; this defines a pipeline-specific outcome.',
                       'No p-value or additional hypothesis test is calculated; the interval is not evidence of functional auditory specialization.']}

definition = {'contrast': '(PT MFG coverage − PT IFG coverage) − (PP MFG coverage − PP IFG coverage)',
              'units': 'percentage points of area-normalized cortical-surface coverage',
              'direction': 'Positive = PT has a more MFG-favoring relative balance than PP (the directional prediction); negative = the opposite relative balance.',
              'participant_estimator': 'Equal-weight mean of the two saved batch-specific mean contrasts. Each batch mean is over 200 fixed-pool, without-replacement count-matching subsamples.',
              'no_pseudoreplication': 'n=5 participants, not 10 batches, 1000 subsamples, millions of seed attempts, or individual streamlines.',
              'primary_unchanged': True}
conditional = {'interval_label': 'Central 95% range of saved count-matching subsamples',
               'purpose': 'Conditional computational sensitivity to which retained paths are chosen at matched count.',
               'calculation': 'For each saved joint draw, average its two batch contrasts; take empirical 2.5th/97.5th percentiles over the 200 saved joint draws, using linear interpolation.',
               'is_population_confidence_interval': False, 'is_anatomical_connection_probability': False,
               'is_total_tracking_model_uncertainty': False,
               'conditional_on': ['Fixed acquired data and all preprocessing/anatomical definitions.', 'Fixed retained tract pools from the two completed tracking batches.', 'Saved within-person matched path count and endpoint rules.'],
               'do_not_combine': 'These ranges are not added to the participant t interval or treated as additional independent participants.',
               'participants': participants}

dump('directional_contrast_uncertainty.json', {'definition': definition, 'participants': participants, 'group_estimate': estimate})
dump('conditional_subsampling_ranges.json', conditional)
write_csv('participant_directional_contrast.csv', participants)
write_csv('averaged_saved_subsampling_draws.csv', derived_draws)
figure = {'type': 'native_scatter_with_independent_mean_interval', 'x_values': list(range(1, 7)),
          'labels': [p['label'] for p in participants] + ['Mean'],
          'participant_y_values_pp': x.tolist(), 'mean_y_value_pp': mean,
          'mean_interval_lower_pp': estimate['ci_lower_pp'], 'mean_interval_upper_pp': estimate['ci_upper_pp'],
          'y_axis': {'minimum': -14, 'maximum': 2, 'major_unit': 2, 'title': 'PT − PP difference in MFG–IFG balance (percentage points)'},
          'x_axis': {'minimum': .5, 'maximum': 6.5, 'major_unit': 1},
          'zero_reference': {'y': 0, 'color': '#999999', 'style': 'dashed'},
          'participant_markers': {'shape': 'circle', 'color': '#222222', 'connect_points': False},
          'mean_marker': {'shape': 'diamond', 'color': '#4472C4'},
          'interval': {'x': 6, 'color': '#4472C4', 'cap_half_width_x': .12, 'label': 'Exploratory 95% CI'},
          'palette_note': 'Neutral dots represent PT-minus-PP contrasts; gold and cyan are reserved for PP and PT source series, not a combined contrast.',
          'recommended_title': 'How uncertain is the directional contrast?',
          'recommended_caption': 'Five participants · Mean −6.01 pp · Exploratory 95% CI: −9.99 to −2.04 pp',
          'show_conditional_intervals_in_main_figure': False,
          'main_interpretation': 'All five estimates are opposite the predicted positive direction; this pilot does not establish a general auditory what/where organization.',
          'source_data': str(OUT / 'directional_contrast_uncertainty.json')}
dump('figure_config.json', figure)

sources = [
    {'id': 'mrtrix_tckgen', 'url': 'https://userdocs.mrtrix.org/en/dev/reference/commands/tckgen.html',
     'section': 'Description: iFOD2; lines 26–27 in retrieved text',
     'supported_claim': 'iFOD2 randomly draws candidate curved paths, weighted by the supplied FOD amplitudes. This algorithm description does not provide calibrated anatomical-connection confidence.'},
    {'id': 'jones_2013', 'url': 'https://doi.org/10.1016/j.neuroimage.2012.06.081',
     'full_text_read': 'https://www.fpamed.com/wp-content/uploads/2018/06/White-matter-integrity-fiber-count-fallacies-of-diffusion-2013.pdf',
     'section': 'PDF page 9 (journal page 247), probabilistic tractography discussion; retrieved lines 777–818',
     'supported_claim': 'Streamline reconstruction frequency is not numerically equivalent to the probability that a true anatomical connection exists. Do not interpret this historical article as ruling out every later uncertainty model.'},
    {'id': 'nist_t_ci', 'url': 'https://itl.nist.gov/div898/software/dataplot/refman1/auxillar/conflimi.htm',
     'section': 'Description; retrieved lines 16–19',
     'supported_claim': 'Student-t mean confidence interval formula and approximate-normality assumption; small samples limit robustness.'}
]
dump('literature_sources.json', sources)

notes = '''Recommended main display: show one unconnected contrast dot per participant and a separate mean marker with an exploratory 95% t-based confidence interval. The observed mean is −6.01 percentage points, with an interval from −9.99 to −2.04 pp. The five individual contrasts are −2.80, −7.03, −4.45, −11.07, and −4.73 pp. Each person contributes one value: the equally weighted mean of the two saved batch contrasts. The interval uses n=5 and 4 degrees of freedom; computational batches and subsamples are not additional participants.

Interpretation: a positive contrast was predicted if PT had a relatively more middle-frontal balance than PP. All five observed estimates are negative. This directional result is opposite that prediction in this exploratory sample. It does not accept H0, establish functional what/where roles, or show that all dorsal/ventral auditory theories are incorrect.

Why an exploratory CI: the interval describes a model-based estimate of a hypothetical population mean, assuming independent, exchangeable participants and approximately normal participant contrasts. Five locally available people were not a probability sample, their processing histories differ (especially S017), and matched path counts also differ. With n=5, distributional assumptions cannot be convincingly checked. The fixed five-person mean itself is known from these saved data; the interval does not express uncertainty about that arithmetic fact. No extra significance test or p-value is introduced.

Why probabilistic tracking is not a CI: iFOD2 randomly samples possible trajectories under the supplied FOD and tracking settings. That stochastic procedure does not automatically quantify whether a path is anatomically true. The participant CI describes across-person variation in a pipeline-defined measurement. It does not propagate acquisition noise, registration/segmentation errors, ROI choices, FOD/model uncertainty, endpoint bias, or unobserved false-positive/false-negative pathways.

Q&A only: the existing 200 draws per person sample retained paths without replacement to equalize counts across PP/PT and two batches. Averaging the two contrasts within each saved draw gives a conditional subsampling range: S003 [−4.67, −1.30], S017 [−8.01, −6.04], S026 [−5.85, −3.17], S029 [−12.59, −9.56], S030 [−5.57, −3.78] pp. Call these central 95% count-matching subsampling ranges, not biological or population confidence intervals. They condition on the completed fixed tract pools and all upstream choices. They are not the sampling uncertainty of the finite-200 mean, and no new Monte Carlo sampling was performed.

Alternatives: five-person nonparametric bootstrap intervals would still depend on a very small empirical distribution and would not repair convenience selection or processing differences. A Bayesian interval would require an explicit model and prior. Treating 200 subsamples, 10 batches, or individual streamlines as the participant sample size is pseudoreplication. A binomial CI on accepted paths would address a tracking-algorithm success probability under strong assumptions, not the current cortical-coverage contrast or biological connection probability.

Sources: MRtrix tckgen documentation (iFOD2); Jones, Knösche & Turner (2013), doi:10.1016/j.neuroimage.2012.06.081, full discussion on probabilistic tracking read; NIST confidence limits for the mean. Exact URLs and read sections are in literature_sources.json.
'''
(OUT / 'recommendation_and_speaker_notes.txt').write_text(notes)
after = {str(p): sha(p) for p in SOURCES}
assert before == after
outputs = {str(p): sha(p) for p in sorted(OUT.iterdir()) if p.is_file() and p.name not in ['manifest.json','verification.json']}
dump('manifest.json', {'created_utc': datetime.now(timezone.utc).isoformat(), 'scope': 'Directional contrast uncertainty augmentation only',
                      'input_sha256': before, 'input_hashes_unchanged': before == after, 'output_sha256': outputs,
                      'numpy_version': np.__version__, 'source_measurement_unit': 'participant',
                      'new_hypothesis_tests': 0, 'new_tracking_runs': 0, 'new_resampling_draws': 0})
dump('verification.json', {'status': 'PASS', 'participant_checks': checks, 'n_participants': 5,
                          'n_saved_joint_draws_per_participant': 200, 'n_derived_rows': len(derived_draws),
                          'source_hashes_unchanged': before == after, 'all_estimates_finite': bool(np.isfinite(x).all()),
                          'draw_csv_hashes_match_original_summary_receipts': True,
                          'independent_formula_check': 'Every saved draw and participant batch mean reconstructed from its four source-by-region coverage columns.',
                          'ci_check': 'Student t(4) quantile, sample SD with ddof=1, equal participant weights.',
                          'no_page_images_rendered_viewed_or_emitted': True})
print(json.dumps({'participants': [{'label': p['label'], 'contrast_pp': p['contrast_pp']} for p in participants],
                  'mean': mean, 'ci': [estimate['ci_lower_pp'], estimate['ci_upper_pp']], 'status': 'PASS', 'output': str(OUT)}, indent=2))
