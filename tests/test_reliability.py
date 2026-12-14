"""Offline tests for evaluation integrity, rank metrics, durable progress and locks."""
import contextlib
import io
import json
import multiprocessing
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.graph import END, START, MessagesState, StateGraph

from tag_discovery_agent import agent, agent_tools, auc_eval, cache, fixed_eval, storage, tag_llm
from scripts import overall_metrics, run_agent


def _increment(path, count):
    file = Path(path)
    for _ in range(count):
        with storage.file_lock(file.with_suffix('.lock')):
            value = json.loads(file.read_text()) if file.exists() else 0
            storage.write_json(file, value + 1)


def _try_lock(path, queue):
    try:
        with storage.file_lock(Path(path), blocking=False):
            queue.put('acquired')
    except RuntimeError:
        queue.put('blocked')


class ReliabilityTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.stack = contextlib.ExitStack()
        self.addCleanup(self.stack.close)
        self.stack.enter_context(patch.dict(os.environ, {
            'TDA_OUT_DIR': str(self.root / 'out'), 'TAG_MODEL_REVISION': 'test-tags',
            'TAG_ANALYSIS_MODEL_REVISION': 'test-analysis', 'FEATURE_EMB_MODEL_REVISION': 'test-embed',
            'PHOENIX_ENDPOINT': '',
        }))
        self.stack.enter_context(patch('requests.post', side_effect=AssertionError('unexpected network')))
        self.stack.enter_context(patch('requests.get', side_effect=AssertionError('unexpected network')))
        cache._model_identity.cache_clear()
        self.products = pd.DataFrame([
            dict(product_code=c, genre='drama', media_format='DVD', age_rating='G',
                 description=c, noun_chunks=[c]) for c in ('a', 'b', 'c')
        ])

    def tag_mocks(self, responder):
        self.stack.enter_context(patch.object(tag_llm, 'product_inputs', return_value=self.products))
        self.stack.enter_context(patch.object(cache, 'implementation', return_value='test-code'))
        self.stack.enter_context(patch.object(tag_llm.time, 'sleep'))
        return self.stack.enter_context(patch.object(tag_llm, '_request', side_effect=responder))

    def session(self):
        return agent_tools.Session(self.root / 'session', 'start', 'prompt')

    @staticmethod
    def response(codes, tags=None):
        return json.dumps({'items': [{'product_code': c, 'tags': tags if tags is not None else ['valid tag'],
                                     'genre': 'drama', 'media_format': 'DVD', 'age_rating': 'G'} for c in codes]})

    def test_invalid_tags_are_rejected(self):
        for tags in ([], [' '], [None], 'tag', [1], ['a'] * 6):
            self.assertFalse(tag_llm.valid_tags(tags))
        self.assertTrue(tag_llm.valid_tags(['valid tag']))

    def test_duplicate_and_empty_responses_do_not_count_as_success(self):
        self.tag_mocks(lambda *_: self.response(['a', 'a'])[:-2] + ', {"product_code": "b", "tags": []}]}')
        self.assertEqual(tag_llm.generate(self.products, tag_llm.PROMPT_V0), [])

    def test_duplicate_with_invalid_first_entry_is_also_rejected(self):
        answer = json.dumps({'items': [
            {'product_code': 'a', 'tags': []},
            {'product_code': 'a', 'tags': ['valid tag']},
            {'product_code': 'a', 'tags': ['another tag']},
        ]})
        self.tag_mocks(lambda *_: answer)
        self.assertEqual(tag_llm.generate(self.products, tag_llm.PROMPT_V0), [])
        self.assertEqual(list(tag_llm.root().glob('requests/*/response.json')), [])


    def test_retry_only_missing_products_and_preserve_successes(self):
        messages = []
        def respond(message, n):
            messages.append(message)
            return self.response(['a', 'c'] if len(messages) == 1 else ['b'])
        self.tag_mocks(respond)
        with contextlib.redirect_stdout(io.StringIO()):
            info = tag_llm.run(codes=['a', 'b', 'c'], workers=1)
        self.assertEqual(info['failed'], 0)
        self.assertEqual(len(messages), 2)
        self.assertIn('"product_code": "b"', messages[1])
        self.assertNotIn('"product_code": "a"', messages[1])
        self.assertEqual(set(tag_llm.read_tags(info['prompt_id'])), {'a', 'b', 'c'})

    def test_incomplete_tags_stop_evaluation_before_any_scores_are_saved(self):
        self.tag_mocks(lambda *_: self.response([], []))
        with patch.object(fixed_eval, 'make_set', return_value={'codes': ['a', 'b', 'c']}), contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaises(tag_llm.IncompleteTagsError):
                fixed_eval.evaluate(tag_llm.PROMPT_V0)
        self.assertEqual(list(self.root.rglob('per_customer.csv')), [])
        coverage = json.loads(next(self.root.rglob('coverage.json')).read_text())
        self.assertEqual(coverage['missing'], 3)

    def test_missing_input_product_is_not_silently_skipped(self):
        self.tag_mocks(lambda *_: self.response(['a', 'b', 'c']))
        with contextlib.redirect_stdout(io.StringIO()), self.assertRaises(tag_llm.IncompleteTagsError):
            tag_llm.make_features(tag_llm.PROMPT_V0, ['a', 'unknown'], workers=1)

    def test_authentication_failure_is_not_retried(self):
        request = self.tag_mocks(lambda *_: (_ for _ in ()).throw(tag_llm.TagAuthenticationError('bad key')))
        with contextlib.redirect_stdout(io.StringIO()), self.assertRaises(tag_llm.TagAuthenticationError):
            tag_llm.run(codes=['a'], workers=1)
        self.assertEqual(request.call_count, 1)
        self.assertEqual(json.loads(next(self.root.rglob('generation_error.json')).read_text())['error'], 'authentication')

    def test_401_and_403_have_clear_errors(self):
        for status in (401, 403):
            response = Mock(status_code=status)
            with patch('requests.post', return_value=response), self.assertRaises(tag_llm.TagAuthenticationError):
                tag_llm._request('message', 1)

    def test_bad_reference_stops_comparison_before_candidate(self):
        error = tag_llm.IncompleteTagsError('ref', 2, ['a'])
        with patch.object(fixed_eval, 'evaluate', side_effect=error) as evaluate:
            with self.assertRaises(fixed_eval.ReferenceEvaluationError):
                fixed_eval.compare('candidate', 'reference')
        evaluate.assert_called_once_with('reference')

    def test_failed_candidate_is_not_eligible_and_has_coverage(self):
        session = self.session()
        state = agent_tools.load(session)
        candidate = {'id': 'H1', 'prompt_id': 'candidate', 'prompt': 'p', 'round': 1,
                     'status': 'candidate', 'mini': {'diff': 1}}
        with patch.object(fixed_eval, 'compare', side_effect=tag_llm.IncompleteTagsError('candidate', 3, ['a'])):
            agent_tools._score_candidate(session, state, candidate)
        self.assertEqual(candidate['status'], 'not_evaluated')
        self.assertNotIn('mini', candidate)
        self.assertEqual(candidate['coverage']['missing'], 1)
        self.assertFalse(agent_tools.is_improved(candidate, state))

    def test_adoption_and_final_reject_interval_crossing_zero(self):
        session = self.session()
        state = agent_tools.load(session)
        candidate = {'id': 'H1', 'prompt_id': 'candidate', 'prompt': 'p', 'round': 1, 'status': 'evaluated',
                     'mini': {'complete': True, 'n': 10, 'diff': .001, 'lo': -.01, 'hi': .02}}
        state['cands']['H1'] = candidate
        agent_tools.save(session, state)
        self.assertFalse(agent_tools.is_improved(candidate, state))
        self.assertIn('error', agent_tools.adopt(session, 'H1')[0])
        self.assertEqual(agent.resolve('{"final":"H1"}', session)['final_id'], 'best')
        candidate['mini']['lo'] = .000001
        self.assertTrue(agent_tools.is_improved(candidate, state))
        candidate['mini']['complete'] = False
        self.assertFalse(agent_tools.is_improved(candidate, state))

    def test_failed_next_round_does_not_change_best(self):
        session = self.session()
        state = agent_tools.load(session)
        state['cands']['H1'] = {'id': 'H1', 'prompt_id': 'candidate', 'prompt': 'p', 'round': 1, 'status': 'evaluated',
                                'mini': {'complete': True, 'n': 10, 'diff': .02, 'lo': .01, 'hi': .03}}
        agent_tools.save(session, state)
        with patch.object(agent_tools.devsets, 'ensure_ranked', side_effect=RuntimeError('failure')):
            with self.assertRaises(RuntimeError):
                agent_tools.adopt(session, 'H1')
        self.assertEqual(agent_tools.load(session)['best_pid'], 'start')

    def test_paired_scores_require_complete_identical_customers(self):
        for other in (pd.Series([.5], index=['a']), pd.Series([.5, np.nan], index=['a', 'b'])):
            with self.assertRaises(ValueError):
                auc_eval.paired_difference(pd.Series([.6, .7], index=['a', 'b']), other)
        result = auc_eval.paired_difference(pd.Series([.500001, .500001], index=['a', 'b']),
                                            pd.Series([.5, .5], index=['a', 'b']))
        self.assertGreater(result['lo'], 0)  # Keep precision for adoption.
        self.assertTrue(result['complete'])

    def test_segment_metrics_preserve_global_ranks(self):
        # History, same-genre truth, new-genre truth, negative.
        vectors = np.array([[1., 0.], [.9, 0.], [.8, 0.], [.1, 0.]])
        customers = {'u': (np.array([0]), np.array([1, 2]), np.array([False, False, False, True]))}
        rows, _ = overall_metrics.score_customers('test', vectors, customers, np.array(['A', 'A', 'B', 'C']))
        cross = next(row for row in rows if row['segment'] == 'cross-sell')
        self.assertEqual(cross['MRR'], .5)
        self.assertEqual(cross['MAP'], .5)
        self.assertEqual(cross['AUC'], 1.)

    def test_tied_ranking_is_deterministic_and_auc_is_half_credit(self):
        vectors = np.ones((4, 2))
        customers = {'u': (np.array([0]), np.array([2]), np.array([False, True, False, True]))}
        rows, _ = overall_metrics.score_customers('test', vectors, customers, np.array(['A'] * 4))
        self.assertEqual(rows[0]['MRR'], .5)  # Item 1 precedes tied truth item 2.
        self.assertEqual(rows[0]['AUC'], .5)

    def test_streamed_messages_survive_actual_graph_failure(self):
        session = self.session()
        def model(state):
            return {'messages': [AIMessage(content='', tool_calls=[{'id': 'call-1', 'name': 'analyze', 'args': {}}])]}
        def failing_tool(state):
            raise RuntimeError('injected failure')
        builder = StateGraph(MessagesState)
        builder.add_node('model', model)
        builder.add_node('failing_tool', failing_tool)
        builder.add_edge(START, 'model')
        builder.add_edge('model', 'failing_tool')
        builder.add_edge('failing_tool', END)
        with patch.object(agent, 'build_graph', return_value=builder.compile()):
            result = agent.run_session(session)
        self.assertIn('injected failure', result['error'])
        self.assertEqual(result['iter_cnt'], 1)
        self.assertEqual(result['tool_calls'][0]['name'], 'analyze')
        saved = json.loads((session.run_dir / 'progress.json').read_text())
        self.assertEqual(saved['status'], 'failed')
        self.assertEqual(saved['messages'], result['messages'])

    def test_successful_stream_and_invalid_final(self):
        session = self.session()
        for content, expected_error in [('{"final":"best","note":"done"}', False), ('not json', True)]:
            graph = Mock()
            graph.stream.return_value = iter([{'messages': [HumanMessage(content='go'), AIMessage(content=content)]}])
            with patch.object(agent, 'build_graph', return_value=graph):
                result = agent.run_session(session)
            self.assertEqual(bool(result['error']), expected_error)

    def test_tool_failure_is_persisted_before_propagation(self):
        session = self.session()
        runtime = SimpleNamespace(context=session, state={'messages': []})
        def failed(session):
            raise fixed_eval.ReferenceEvaluationError('reference missing')
        with self.assertRaises(fixed_eval.ReferenceEvaluationError):
            agent._run_tool(runtime, 'evaluate', failed)
        event = json.loads(next((session.run_dir / 'tool_events').glob('*.json')).read_text())
        self.assertEqual(event['status'], 'failed')

    def test_cli_setup_failure_is_saved_and_exits_nonzero(self):
        args = SimpleNamespace(run_id='example', rounds=3, analyze=3, combos=3, seed_offset=0, start=None, message=None)
        with patch.object(run_agent, 'parse_args', return_value=args), patch.object(run_agent, 'prepare_start', side_effect=RuntimeError('setup failed')), contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaises(SystemExit) as caught:
                run_agent.main()
        self.assertEqual(caught.exception.code, 1)
        session_file = tag_llm.root() / 'agent' / 'example' / 'session.json'
        self.assertIn('setup failed', json.loads(session_file.read_text())['error'])
        with patch.object(run_agent, 'parse_args', return_value=args), self.assertRaises(SystemExit):
            run_agent.main()

    def test_atomic_failure_keeps_previous_file(self):
        file = self.root / 'result.json'
        storage.write_json(file, {'valid': True})
        def failed(temp):
            temp.write_text('broken')
            raise OSError('disk error')
        with self.assertRaises(OSError):
            storage.atomic_write(file, failed)
        self.assertEqual(json.loads(file.read_text()), {'valid': True})
        self.assertEqual(list(self.root.glob('.result.json.*')), [])

    def test_processes_cannot_lose_state_updates(self):
        context = multiprocessing.get_context('spawn')
        file = self.root / 'counter.json'
        processes = [context.Process(target=_increment, args=(str(file), 10)) for _ in range(2)]
        for process in processes:
            process.start()
        for process in processes:
            process.join(timeout=20)
            if process.is_alive():
                process.terminate()
                process.join()
                self.fail('worker did not finish')
            self.assertEqual(process.exitcode, 0)
        self.assertEqual(json.loads(file.read_text()), 20)

    def test_second_process_cannot_claim_active_lock(self):
        context = multiprocessing.get_context('spawn')
        queue = context.Queue()
        file = self.root / 'active.lock'
        with storage.file_lock(file):
            process = context.Process(target=_try_lock, args=(str(file), queue))
            process.start()
            process.join(timeout=20)
            if process.is_alive():
                process.terminate()
                process.join()
                self.fail('lock check did not finish')
            self.assertEqual(process.exitcode, 0)
            self.assertEqual(queue.get(timeout=2), 'blocked')
        queue.close()
