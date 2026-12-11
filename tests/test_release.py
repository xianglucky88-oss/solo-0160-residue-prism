"""Acceptance tests for the residueprism.relay publication protocol.

Run from /workspace with either::

    python3 -m unittest discover -s tests -v

or directly::

    python3 tests/test_release.py

Only the Python standard library is required.
"""

import json
import os
import subprocess
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from residueprism.relay import (  # noqa: E402
    Coordinator, HoldoutBatch, Observation, ParameterRegistry, QueryItem,
    RoundSpec, Shard, STATUS_INCOMPLETE, STATUS_NON_UNIQUE, STATUS_OK,
    ComboRequest, centralized_reference)
from residueprism.relay.acceptance import (  # noqa: E402
    ROUND, build_coordinator, build_logical_world, run_acceptance)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def hand_world():
    """Small exact-linear world with a locked common coordinate."""
    reg = ParameterRegistry()
    reg.declare('c0', 'common')
    reg.declare('c1', 'common')
    reg.add_alias('gain', 'c0')
    reg.add_alias('off', 'c1')
    reg.declare_station_bias('A')
    reg.declare_station_bias('B')
    old = {'c0': 1.0, 'c1': 2.0, 'bias:A': 0.1, 'bias:B': -0.2}
    spec = RoundSpec(
        'R1', expected_shards=('sA', 'sB'),
        shard_stations={'sA': 'A', 'sB': 'B'},
        old_values=old, locked=('c1',),
        combos=(ComboRequest('cg', {'gain': 2.0, 'off': 1.0}),))
    shard_a = Shard('R1', 'sA', 'A', (
        Observation('o1', 'R1', 'A', 1.0, 0.3, {'gain': 1.0, 'bias': 1.0},
                    reading=6.7, prediction_old=7.0),
        Observation('o2', 'R1', 'A', 2.0, -0.1, {'c0': 2.0, 'bias': 1.0}),
    ))
    shard_b = Shard('R1', 'sB', 'B', (
        Observation('o3', 'R1', 'B', 1.0, 0.05, {'off': 1.0, 'bias': 1.0}),))
    batch = HoldoutBatch('H1', 'R1', (
        QueryItem('q1', 'A', 5.0, {'gain': 1.0, 'bias': 1.0}),
        QueryItem('q2', 'B', 9.0, {'off': 1.0, 'bias': 1.0}),
        QueryItem('qAbias', 'A', 1.0, {'bias': 1.0}),
    ))
    return reg, spec, shard_a, shard_b, batch


def publish_hand(store_dir=None):
    reg, spec, sa, sb, batch = hand_world()
    coord = Coordinator(reg, store_dir=store_dir)
    coord.register_round(spec)
    coord.receive(sa)
    coord.receive(sb)
    coord.register_batch(batch)
    outcome = coord.publish_round('R1')
    assert outcome.ok, outcome.reasons
    return coord, outcome


class IdentityTests(unittest.TestCase):
    def test_alias_and_shared_station_bias(self):
        coord, outcome = publish_hand()
        rel = outcome.release
        # Alias spellings collapse to one canonical common column.
        self.assertEqual(rel.batch.coords,
                         ('bias:A', 'bias:B', 'c0', 'c1'))
        self.assertEqual(rel.calibration.n_free, 3)  # c1 locked
        self.assertEqual(rel.calibration.rank, 3)
        # Hand solution: d_c0=0.4, d_biasA=-0.7, d_biasB=-0.05.
        deltas = {cu.cid: cu.delta for cu in rel.calibration.coordinate_updates}
        self.assertAlmostEqual(deltas['c0'], 0.4, places=12)
        self.assertAlmostEqual(deltas['bias:A'], -0.7, places=12)
        self.assertAlmostEqual(deltas['bias:B'], -0.05, places=12)
        self.assertEqual(deltas['c1'], 0.0)  # locked keeps old value
        self.assertAlmostEqual(rel.calibration.loss_optimal, 0.0, places=10)

    def test_report_audits_every_residual_and_combo(self):
        coord, outcome = publish_hand()
        report = outcome.release.report
        residuals = {o['obs_id']: o['residual_old'] for o in report['observations']}
        self.assertEqual(residuals, {'o1': 0.3, 'o2': -0.1, 'o3': 0.05})
        # The o1 audit chain verifies residual == prediction_old - reading.
        o1 = next(o for o in report['observations'] if o['obs_id'] == 'o1')
        self.assertAlmostEqual(o1['prediction_old'] - o1['reading'], o1['residual_old'])
        self.assertAlmostEqual(report['loss']['optimal'], 0.0, delta=1e-12)
        combo = report['queried_combinations'][0]
        self.assertEqual(combo['name'], 'cg')
        self.assertTrue(combo['unique'])
        self.assertAlmostEqual(combo['old_value'], 4.0, places=12)   # 2*1 + 2
        self.assertAlmostEqual(combo['updated_value'], 4.8, places=12)  # +2*0.4
        # Report is strict-JSON serializable (no NaN/Infinity).
        text = json.dumps(report, allow_nan=False)
        self.assertIn('"optimal"', text)

    def test_holdout_old_and_first_order_predictions(self):
        coord, _ = publish_hand()
        answer = coord.answer_batch('H1', 'R1#v1')
        by_id = {i.query_id: i for i in answer.items}
        self.assertEqual(answer.release_id, 'R1#v1')
        self.assertEqual(by_id['q1'].status, STATUS_OK)
        self.assertAlmostEqual(by_id['q1'].prediction_old, 5.0)
        self.assertAlmostEqual(by_id['q1'].first_order_update, -0.3, places=12)
        self.assertAlmostEqual(by_id['q1'].prediction_updated, 4.7, places=12)
        self.assertAlmostEqual(by_id['q2'].prediction_updated, 8.95, places=12)
        self.assertAlmostEqual(by_id['qAbias'].prediction_updated, 0.3, places=12)


class GateTests(unittest.TestCase):
    def test_duplicate_retransmission_counts_once(self):
        reg, spec, sa, sb, batch = hand_world()
        coord = Coordinator(reg)
        coord.register_round(spec)
        coord.receive(sa)
        coord.receive(sa)  # identical retransmission
        coord.receive(sb)
        coord.register_batch(batch)
        out = coord.publish_round('R1')
        self.assertTrue(out.ok, out.reasons)
        self.assertEqual(out.gate['duplicate_submissions'], 1)
        self.assertEqual(out.gate['valid_observations'], 3)
        # Idempotent republish returns the same immutable release.
        again = coord.publish_round('R1')
        self.assertTrue(again.reused)
        self.assertEqual(again.release.id, 'R1#v1')

    def test_duplicate_observation_across_shards_counts_once(self):
        reg, spec, sa, sb, batch = hand_world()
        extra = Shard('R1', 'sA-copy', 'A', (
            Observation('o1', 'R1', 'A', 1.0, 0.3, {'gain': 1.0, 'bias': 1.0}),))
        spec = RoundSpec('R1', expected_shards=('sA', 'sB', 'sA-copy'),
                          shard_stations={'sA': 'A', 'sB': 'B', 'sA-copy': 'A'},
                          old_values=spec.old_values, locked=('c1',),
                          combos=spec.combos)
        coord = Coordinator(reg)
        coord.register_round(spec)
        for sh in (sa, sb, extra):
            coord.receive(sh)
        coord.register_batch(batch)
        out = coord.publish_round('R1')
        self.assertTrue(out.ok, out.reasons)
        self.assertEqual(out.gate['valid_observations'], 3)
        self.assertTrue(any(n['kind'] == 'observation' for n in out.gate['duplicate_observations']))

    def test_missing_shard_blocks_and_query_is_incomplete(self):
        reg, spec, sa, sb, batch = hand_world()
        spec = RoundSpec('R1', expected_shards=('sA', 'sB', 'sC'),
                          shard_stations={'sA': 'A', 'sB': 'B', 'sC': 'C'},
                          old_values=spec.old_values, locked=('c1',), combos=spec.combos)
        coord = Coordinator(reg)
        coord.register_round(spec)
        coord.receive(sa)
        coord.receive(sb)
        coord.register_batch(batch)
        out = coord.publish_round('R1')
        self.assertFalse(out.ok)
        self.assertTrue(any('missing_shard:R1:sC' in r for r in out.reasons))
        answer = coord.answer_batch('H1')
        self.assertFalse(answer.published)
        self.assertIsNone(answer.release_id)
        self.assertTrue(all(i.status == STATUS_INCOMPLETE for i in answer.items))

    def test_same_number_same_version_conflict_blocks(self):
        reg, spec, sa, sb, batch = hand_world()
        rogue = Shard('R1', 'sX', 'A', (
            Observation('o1', 'R1', 'A', 1.0, 123.0, {'gain': 1.0, 'bias': 1.0}),))
        spec = RoundSpec('R1', expected_shards=('sA', 'sB'),
                          shard_stations=spec.shard_stations,
                          old_values=spec.old_values, locked=('c1',), combos=spec.combos)
        coord = Coordinator(reg)
        coord.register_round(spec)
        for sh in (sa, sb, rogue):
            coord.receive(sh)
        coord.register_batch(batch)
        out = coord.publish_round('R1')
        self.assertFalse(out.ok)
        self.assertTrue(any('obs_conflict:o1@R1' in r for r in out.reasons))

    def test_same_shard_id_different_content_conflicts(self):
        reg, spec, sa, sb, batch = hand_world()
        bad = Shard('R1', 'sA', 'A', (
            Observation('o9', 'R1', 'A', 1.0, 1.0, {'c0': 1.0}),))
        coord = Coordinator(reg)
        coord.register_round(spec)
        coord.receive(sa)
        coord.receive(bad)
        coord.receive(sb)
        coord.register_batch(batch)
        out = coord.publish_round('R1')
        self.assertFalse(out.ok)
        self.assertTrue(any('shard_conflict:R1:sA' in r for r in out.reasons))

    def test_invalid_weight_rejected_at_ingest(self):
        with self.assertRaises(Exception):
            Observation('bad', 'R1', 'A', 0.0, 1.0, {'c0': 1.0})


class UniquenessAndLifecycleTests(unittest.TestCase):
    def test_revocation_marks_null_sensitive_queries_non_unique(self):
        coord, out1 = publish_hand()
        self.assertEqual(out1.release.id, 'R1#v1')
        coord.revoke_station('R1', 'A')
        out2 = coord.publish_round('R1')
        self.assertTrue(out2.ok, out2.reasons)
        self.assertEqual(out2.release.id, 'R1#v2')
        self.assertIn('A', out2.gate['revoked_stations'])
        self.assertIn('sA', out2.gate['withdrawn_shards'])
        answer = coord.answer_batch('H1', 'latest')
        by_id = {i.query_id: i for i in answer.items}
        # A's bias and c0 columns are now unconstrained null directions.
        self.assertEqual(by_id['q1'].status, STATUS_NON_UNIQUE)
        self.assertIsNone(by_id['q1'].prediction_updated)
        self.assertEqual(by_id['qAbias'].status, STATUS_NON_UNIQUE)
        # Station B bias remains identified; its query stays numeric.
        self.assertEqual(by_id['q2'].status, STATUS_OK)
        self.assertAlmostEqual(by_id['q2'].prediction_updated, 8.95, places=12)
        # The original release is still answered with the original numbers.
        old = coord.answer_batch('H1', 'R1#v1')
        self.assertEqual(old.release_id, 'R1#v1')
        old_by = {i.query_id: i for i in old.items}
        self.assertEqual(old_by['q1'].status, STATUS_OK)
        self.assertAlmostEqual(old_by['q1'].prediction_updated, 4.7, places=12)
        # A never-published version reference yields incomplete marks.
        ghost = coord.answer_batch('H1', 'R1#v7')
        self.assertFalse(ghost.published)
        self.assertTrue(all(i.status == STATUS_INCOMPLETE for i in ghost.items))
        self.assertEqual([v['version'] for v in coord.list_versions('R1')], [1, 2])

    def test_correction_creates_new_release_and_keeps_old(self):
        coord, before = publish_hand()
        before_answer = coord.answer_batch('H1', 'R1#v1')
        corrected_b = Shard('R1', 'sB', 'B', (
            Observation('o3', 'R1', 'B', 1.0, 0.9, {'off': 1.0, 'bias': 1.0}),))
        coord.correct_station('R1', 'B', [corrected_b])
        out2 = coord.publish_round('R1')
        self.assertTrue(out2.ok, out2.reasons)
        self.assertEqual(out2.release.version, 2)
        after = coord.answer_batch('H1', 'latest')
        q2 = next(i for i in after.items if i.query_id == 'q2')
        # r=0.9 -> d_biasB=-0.9 -> 9.0 - 0.9 = 8.1 (locked c1 contributes 0).
        self.assertAlmostEqual(q2.prediction_updated, 8.1, places=12)
        old = coord.answer_batch('H1', 'R1#v1')
        old_q2 = next(i for i in old.items if i.query_id == 'q2')
        self.assertAlmostEqual(old_q2.prediction_updated, 8.95, places=12)
        self.assertEqual(
            [i.prediction_updated for i in old.items],
            [i.prediction_updated for i in before_answer.items])

    def test_revocation_order_independence(self):
        world = build_logical_world()

        def replay(order):
            coord = build_coordinator(world, 'station', seed=71)
            first = coord.publish_round(ROUND)
            assert first.ok
            for changes in order:
                result = coord.apply_changes(ROUND, changes)
                out = coord.publish_round(ROUND)
                assert out.ok, out.reasons
                self.assertEqual(set(result), {c['station'] for c in changes})
            final = coord.releases[-1]
            answer = coord.answer_batch('H1').to_dict()
            snap = {item['query_id']: (item['status'], item['prediction_updated'])
                    for item in answer['items']}
            return final.fingerprint, snap

        ab = [
            [{'station': 'A', 'action': 'revoke'}],
            [{'station': 'B', 'action': 'revoke'}],
        ]
        ba = [
            [{'station': 'B', 'action': 'revoke'}],
            [{'station': 'A', 'action': 'revoke'}],
        ]
        fp_ab, snap_ab = replay(ab)
        fp_ba, snap_ba = replay(ba)
        self.assertEqual(fp_ab, fp_ba)
        self.assertEqual(snap_ab, snap_ba)

    def test_persistence_round_trip(self):
        with tempfile.TemporaryDirectory() as tmp:
            state = os.path.join(tmp, 'state')
            coord, _ = publish_hand(store_dir=state)
            coord.revoke_station('R1', 'A')
            coord.publish_round('R1')
            corrected_b = Shard('R1', 'sB', 'B', (
                Observation('o3', 'R1', 'B', 1.0, 0.9, {'off': 1.0, 'bias': 1.0}),))
            coord.correct_station('R1', 'B', [corrected_b])
            coord.publish_round('R1')
            live_latest = coord.answer_batch('H1', 'latest').to_dict()
            live_v1 = coord.answer_batch('H1', 'R1#v1').to_dict()
            reloaded = Coordinator(store_dir=state)
            self.assertEqual([r.id for r in reloaded.releases],
                             ['R1#v1', 'R1#v2', 'R1#v3'])
            self.assertEqual(reloaded.answer_batch('H1', 'latest').to_dict(), live_latest)
            self.assertEqual(reloaded.answer_batch('H1', 'R1#v1').to_dict(), live_v1)
            latest_answer = reloaded.answer_batch('H1', 'latest')
            latest_q2 = next(i for i in latest_answer.items if i.query_id == 'q2')
            self.assertAlmostEqual(latest_q2.prediction_updated, 8.1, places=12)
            # Report artifact on disk is strict JSON.
            with open(os.path.join(state, 'releases', 'R1__v1.json'), encoding='utf-8') as fh:
                blob = json.load(fh)
            self.assertIn('report', blob)
            self.assertEqual(blob['id'], 'R1#v1')
            with open(os.path.join(state, 'state.json'), encoding='utf-8') as fh:
                state_blob = json.load(fh)
            self.assertTrue(any(c['station'] == 'A' and c['action'] == 'revoke'
                                for c in state_blob['controls']))
            self.assertTrue(any(c['station'] == 'B' and c['action'] == 'correct'
                                for c in state_blob['controls']))


class CentralizedAgreementTests(unittest.TestCase):
    def test_acceptance_drill_and_1e_minus_9_bound(self):
        summary = run_acceptance(verbose=False)
        self.assertTrue(summary['ok'], summary['errors'])
        self.assertEqual(summary['error_count'], 0)
        self.assertLessEqual(summary['max_abs_error'], 1e-9)
        self.assertGreaterEqual(summary['determinable_values_compared'], 100)

    def test_direct_centralized_reference_agreement_full_rank(self):
        # Independent normal-equation/RREF solve on the hand world's rows.
        coord, _ = publish_hand()
        cal = coord.release_index['R1#v1'].calibration
        rows = list(coord.release_index['R1#v1'].batch.row_vectors())
        ref = centralized_reference(rows, cal.n_free)
        self.assertEqual(ref.rank, cal.rank)
        self.assertAlmostEqual(ref.loss, cal.loss_optimal, delta=1e-12)
        for cu in cal.coordinate_updates:
            if cu.locked:
                continue
            pos = cal.free_index[cu.cid]
            self.assertAlmostEqual(cu.delta, ref.delta_free[pos], delta=1e-9)


class CliTests(unittest.TestCase):
    def test_cli_selftest_subprocess(self):
        proc = subprocess.run(
            [sys.executable, '-B', '-m', 'residueprism.relay.cli', 'selftest'],
            cwd=ROOT, capture_output=True, text=True, timeout=180)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        payload = json.loads(proc.stdout)
        self.assertTrue(payload['ok'])
        self.assertLessEqual(payload['max_abs_error'], 1e-9)

    def test_package_workflow_entry_subprocess(self):
        proc = subprocess.run(
            [sys.executable, '-B', '-m', 'residueprism', 'release_calibration'],
            cwd=ROOT, capture_output=True, text=True, timeout=180)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        payload = json.loads(proc.stdout)
        self.assertEqual(payload['example'], 'release_calibration')
        self.assertLessEqual(payload['max_abs_error'], 1e-9)

    def test_bare_module_runs_all_workflows(self):
        proc = subprocess.run(
            [sys.executable, '-B', '-m', 'residueprism'],
            cwd=ROOT, capture_output=True, text=True, timeout=300)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        examples = [json.loads(line)['example'] for line in proc.stdout.splitlines() if line]
        self.assertIn('release_calibration', examples)
        self.assertEqual(len(examples), 11)

    def test_cli_file_flow_and_query(self):
        with tempfile.TemporaryDirectory() as tmp:
            state = os.path.join(tmp, 'state')
            inp = os.path.join(tmp, 'in')
            os.makedirs(inp)
            reg, spec, sa, sb, batch = hand_world()
            files = {
                'registry.json': reg.to_dict(),
                'round.json': spec.to_dict(),
                'batch.json': batch.to_dict(),
                'shard-a.json': sa.to_dict(),
                'shard-b.json': {'shards': [sb.to_dict()]},
            }
            for name, payload in files.items():
                with open(os.path.join(inp, name), 'w', encoding='utf-8') as fh:
                    json.dump(payload, fh)

            def run_cli(*args):
                proc = subprocess.run(
                    [sys.executable, '-B', '-m', 'residueprism.relay.cli', *args],
                    cwd=ROOT, capture_output=True, text=True, timeout=120)
                self.assertEqual(proc.returncode, 0, proc.stderr + proc.stdout)
                return json.loads(proc.stdout)

            run_cli('register-registry', '--state', state, '--file', os.path.join(inp, 'registry.json'))
            run_cli('register-round', '--state', state, '--file', os.path.join(inp, 'round.json'))
            run_cli('register-batch', '--state', state, '--file', os.path.join(inp, 'batch.json'))
            run_cli('receive', '--state', state, '--file', os.path.join(inp, 'shard-a.json'))
            run_cli('receive', '--state', state, '--file', os.path.join(inp, 'shard-b.json'))
            pub = run_cli('publish', '--state', state, '--round', 'R1')
            self.assertTrue(pub['ok'])
            ans = run_cli('query', '--state', state, '--batch', 'H1', '--release', 'R1#v1')
            q1 = next(i for i in ans['items'] if i['query_id'] == 'q1')
            self.assertEqual(q1['status'], STATUS_OK)
            self.assertAlmostEqual(q1['prediction_updated'], 4.7, delta=1e-9)
            run_cli('revoke', '--state', state, '--round', 'R1', '--station', 'A')
            pub2 = run_cli('publish', '--state', state, '--round', 'R1')
            self.assertTrue(pub2['ok'])
            latest = run_cli('query', '--state', state, '--batch', 'H1', '--release', 'latest')
            self.assertEqual(latest['release_id'], 'R1#v2')
            q1v2 = next(i for i in latest['items'] if i['query_id'] == 'q1')
            self.assertEqual(q1v2['status'], STATUS_NON_UNIQUE)
            old = run_cli('query', '--state', state, '--batch', 'H1', '--release', 'R1#v1')
            self.assertEqual(old['release_id'], 'R1#v1')


if __name__ == '__main__':
    unittest.main(verbosity=2)
