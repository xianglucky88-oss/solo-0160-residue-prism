"""Contract tests for the residueprism revision review protocol.

Runs with either:

    python3.11 -m unittest discover -s tests -v
    python3.11 -m pytest tests/

The heavier randomized oracle/invariance suite lives in
``tools/verify_review.py`` (691 checks, exit code 0).
"""

import math
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from residueprism.review import (  # noqa: E402
    DEGENERATE,
    NEGATIVE_CURVATURE,
    NON_STATIONARY,
    POSITIVE_DEFINITE,
    ReviewService,
    review_duty,
    run_heldout_station,
    run_job,
)
from residueprism.review_demo import (  # noqa: E402
    affine_job_request,
    affine_reference_response,
    affine_revision_shards,
    degenerate_release,
    degenerate_shards,
    demo_report,
    nonstationary_release,
    nonstationary_shards,
    quadratic_pd_job,
    saddle_release,
    saddle_shards,
)


class VerdictClassificationTests(unittest.TestCase):
    def test_four_verdict_families(self):
        self.assertEqual(review_duty(saddle_release(), saddle_shards()).verdict,
                         NEGATIVE_CURVATURE)
        self.assertEqual(review_duty(degenerate_release(), degenerate_shards()).verdict,
                         DEGENERATE)
        self.assertEqual(review_duty(nonstationary_release(), nonstationary_shards()).verdict,
                         NON_STATIONARY)
        job = run_job(affine_job_request())
        self.assertEqual(job['duty']['verdict'], POSITIVE_DEFINITE)

    def test_quadratic_positive_definite_response(self):
        qj = quadratic_pd_job()
        duty = review_duty(qj['release'], qj['shards'])
        self.assertEqual(duty.verdict, POSITIVE_DEFINITE)
        self.assertIsNotNone(duty.parameter_response)
        self.assertLess(abs(duty.parameter_response[0] + 0.05), 1e-12)


class AffineResponseAndStationTests(unittest.TestCase):
    def setUp(self):
        self.job = run_job(affine_job_request())
        self.duty = self.job['duty']

    def test_parameter_response_matches_independent_reference(self):
        self.assertEqual(self.duty['parameter_response_status'], 'available')
        expected = affine_reference_response()
        for got, exp in zip(self.duty['parameter_response'], expected):
            self.assertLess(abs(got - exp), 1e-9)

    def test_station_identity_mask_and_chained_response(self):
        self.assertEqual(len(self.job['stations']), 1)
        st = self.job['stations'][0]
        self.assertEqual(st['mask'], [True] * 5 + [False, False])
        self.assertEqual([i['sample_id'] for i in st['items']],
                         ['h-0', 'h-1', 'h-2', 'h-3', 'h-4', None, 'pad-slot'])
        dg, db = affine_reference_response()
        valid = [i for i in st['items'] if i['valid']]
        xs = (0.5, 1.5, 2.25, -1.0, 3.0)
        for item, x in zip(valid, xs):
            self.assertLess(abs(item['prediction'] - (2 * x + 1)), 1e-9)
            self.assertLess(abs(item['response'] - (x * dg + db)), 1e-9)
            self.assertEqual(item['response_status'], 'available')
        for item in st['items']:
            if not item['valid']:
                self.assertIsNone(item['prediction'])
                self.assertIsNone(item['response'])

    def test_station_delivers_predictions_when_response_pending(self):
        from residueprism.review_demo import affine_heldout_batches, affine_prediction_model
        duty = review_duty(nonstationary_release(), nonstationary_shards())
        self.assertEqual(duty.verdict, NON_STATIONARY)
        model = affine_prediction_model(gain=0.3, bias=-0.7,
                                        version='nonstat-v1', job_id='job-nonstationary')
        batch = affine_heldout_batches()[0]
        batch['version'] = 'nonstat-v1'
        report = run_heldout_station(model, duty, batch)
        self.assertEqual(report.prediction_status, 'ok')
        self.assertEqual(report.prediction_response_status, 'not_delivered')
        self.assertEqual(report.valid_count, 5)
        self.assertTrue(all(i['response'] is None for i in report.items if i['valid']))


class MaterialStatusTests(unittest.TestCase):
    def test_missing_materials_distinct(self):
        req = affine_job_request()
        req['expected_stations'] = ['station-north', 'station-south']
        req['revision_shards'] = affine_revision_shards(
            partition={'station-north': ('c-1', 'c-3')})
        duty = run_job(req)['duty']
        self.assertEqual(duty['review_status'], 'missing_materials')
        self.assertEqual(duty['parameter_response_status'], 'missing_materials')
        self.assertIsNone(duty['parameter_response'])
        self.assertEqual(duty['verdict'], POSITIVE_DEFINITE)

    def test_mixed_version_distinct(self):
        req = affine_job_request()
        req['revision_shards'] = affine_revision_shards(version='affine-v0')
        duty = run_job(req)['duty']
        self.assertEqual(duty['review_status'], 'version_mismatch')
        self.assertEqual(duty['parameter_response_status'], 'version_mismatch')
        self.assertIsNone(duty['parameter_response'])

    def test_legal_zero_response(self):
        duty = review_duty(affine_job_request()['release'], [])
        self.assertEqual(duty.parameter_response_status, 'available')
        self.assertEqual(duty.parameter_response, (0.0, 0.0))
        self.assertTrue(duty.zero_response)

    def test_conflicting_shards_distinct(self):
        req = affine_job_request()
        req['revision_shards'] = [
            {'shard_id': 'a', 'station_id': 's1',
             'job_id': req['job_id'], 'version': req['version'],
             'records': [{'sample_id': 'c-1',
                          'changes': [{'input': 'y/c-1', 'value': 100.0}]}]},
            {'shard_id': 'b', 'station_id': 's2',
             'job_id': req['job_id'], 'version': req['version'],
             'records': [{'sample_id': 'c-1',
                          'changes': [{'input': 'y/c-1', 'value': 101.0}]}]},
        ]
        duty = run_job(req)['duty']
        self.assertEqual(duty['review_status'], 'revision_conflict')
        self.assertTrue(duty['conflicts'])


class VersionRetentionTests(unittest.TestCase):
    def test_old_version_reviewable_after_failed_order(self):
        service = ReviewService()
        release = affine_job_request()['release']
        service.publish_release(release, order_id='pub')
        first = service.review(release['job_id'], release['version'],
                               affine_revision_shards())
        resp = tuple(first.parameter_response)
        failed = service.process_order({
            'order_id': 'bad', 'kind': 'publish',
            'release': {'job_id': release['job_id'], 'version': 'v2-bad',
                        'graph': {'nodes': []}, 'point': []}})
        self.assertEqual(failed['status'], 'failed')
        second = service.review(release['job_id'], release['version'],
                                affine_revision_shards())
        self.assertEqual(tuple(second.parameter_response), resp)
        self.assertEqual(service.archive.versions(release['job_id']),
                         (release['version'],))


class DemoSelfCheckTests(unittest.TestCase):
    def test_demo_report_all_checks_pass(self):
        report = demo_report()
        self.assertEqual(report['checks_failed'], 0)
        self.assertGreaterEqual(report['checks_passed'], 40)


if __name__ == '__main__':
    unittest.main(verbosity=2)
