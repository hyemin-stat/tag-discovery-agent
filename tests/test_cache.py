"""Offline regression tests: python -m unittest discover -s tests -v."""
import json
import os
import tempfile
import unittest
import warnings
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd
import requests

from tag_discovery_agent import cache, tag_llm, feature_embed, fixed_eval, auc_eval, steps
from tag_discovery_agent import config, content_rec_eval_v3 as rec, dev, devsets, feature_baseline_v1


class CacheTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.folder = Path(self.temp.name)
        self.env = patch.dict(os.environ, {
            'TDA_OUT_DIR': str(self.folder / 'out'), 'TDA_SOURCE_DIR': str(self.folder / 'source'),
            'TAG_MODEL_REVISION': 'tags-v1', 'TAG_ANALYSIS_MODEL_REVISION': 'analysis-v1',
            'FEATURE_EMB_MODEL_REVISION': 'embed-v1', 'PHOENIX_ENDPOINT': '',
        })
        self.env.start()
        self.addCleanup(self.env.stop)
        cache._model_identity.cache_clear()
        feature_embed._cache.clear()
        # No accidental outbound HTTP is permitted in these tests.
        self.http = patch.object(requests, 'post', side_effect=AssertionError('unexpected HTTP POST'))
        self.http.start()
        self.addCleanup(self.http.stop)
        self.get = patch.object(requests, 'get', side_effect=AssertionError('unexpected HTTP GET'))
        self.get.start()
        self.addCleanup(self.get.stop)
        self.products = pd.DataFrame([
            dict(product_code=c, genre='drama', media_format='DVD', age_rating='G',
                 description='description ' + c, noun_chunks=['phrase ' + c]) for c in ['a', 'b', 'c']])

    @staticmethod
    def tag_response(message, n):
        items = [json.loads(line) for line in message.split('Products:\n')[-1].splitlines()]
        return json.dumps({'items': [{**{k: x[k] for k in ['product_code', *tag_llm.COPIED_FIELDS]},
                                      'tags': ['tag ' + x['description']]} for x in items]})

    def test_identity_detects_revision_without_persisting_credentials_or_endpoint(self):
        response = Mock()
        response.json.return_value = {'data': [{'id': 'model', 'revision': 'sha-123'}]}
        with patch.dict(os.environ, {'TEST_KEY': 'secret'}), patch.object(requests, 'get', return_value=response) as get:
            identity = cache.model_identity('https://host/v1/embeddings', 'model', 'UNSET_REV', 'TEST_KEY')
        self.assertEqual(identity, {'model': 'model', 'revision': 'sha-123'})
        self.assertEqual(get.call_args.kwargs['headers'], {'Authorization': 'Bearer secret'})
        self.assertNotIn('secret', json.dumps(identity))
        self.assertNotIn('host', json.dumps(identity))

    def test_unknown_alias_uses_stable_metadata_fingerprint(self):
        response = Mock()
        response.json.return_value = {'data': [{'id': 'alias', 'created': 123, 'root': '/models/alias'}]}
        with patch.object(requests, 'get', return_value=response), warnings.catch_warnings(record=True) as notices:
            warnings.simplefilter("always")
            first = cache.model_identity('https://host/v1/embeddings', 'alias', 'UNSET_REV', 'UNSET_KEY')
            cache._model_identity.cache_clear()
            with patch.object(cache, '_PROCESS_SCOPE', 'another-process'):
                second = cache.model_identity('https://host/v1/embeddings', 'alias', 'UNSET_REV', 'UNSET_KEY')
        self.assertEqual(first, second)
        self.assertIn('metadata_fingerprint', first)
        self.assertEqual(len(notices), 2)

    def test_unavailable_identity_is_process_scoped(self):
        with patch.object(requests, 'get', side_effect=requests.ConnectionError), self.assertWarns(RuntimeWarning):
            identity = cache.model_identity('https://host/v1/embeddings', 'alias', 'UNSET_REV', 'UNSET_KEY')
        self.assertIn('process_scope', identity)

    def test_same_revision_on_another_server_has_same_identity(self):
        first = cache.model_identity('https://a/v1/embeddings', 'model', 'TAG_MODEL_REVISION', 'UNSET_KEY')
        second = cache.model_identity('https://b/v1/embeddings', 'model', 'TAG_MODEL_REVISION', 'UNSET_KEY')
        self.assertEqual(first, second)

    def test_tag_id_excludes_analysis_and_embedding_settings(self):
        original = tag_llm.prompt_id('prompt')
        with patch.dict(os.environ, {'TAG_ANALYSIS_MODEL_REVISION': 'analysis-v2', 'FEATURE_EMB_MODEL_REVISION': 'embed-v2'}), patch.object(tag_llm, 'LOCAL_MODEL', 'another-analyst'):
            self.assertEqual(original, tag_llm.prompt_id('prompt'))
        with patch.dict(os.environ, {'TAG_MODEL_REVISION': 'tags-v2'}):
            self.assertNotEqual(original, tag_llm.prompt_id('prompt'))
        with patch.object(tag_llm, 'LLM_MODEL', 'another-tag-model'):
            self.assertNotEqual(original, tag_llm.prompt_id('prompt'))
        with patch.object(tag_llm, 'TOKENS_PER_ITEM', 151):
            self.assertNotEqual(original, tag_llm.prompt_id('prompt'))

    def test_exact_batch_request_cache_and_changed_product(self):
        with patch.object(tag_llm, '_request', side_effect=self.tag_response) as request, patch.object(cache, 'implementation', return_value='test-code'):
            first = tag_llm.generate(self.products.iloc[:2], tag_llm.PROMPT_V0)
            self.assertEqual(first, tag_llm.generate(self.products.iloc[:2], tag_llm.PROMPT_V0))
            self.assertEqual(request.call_count, 1)
            tag_llm.generate(self.products.iloc[[0]], tag_llm.PROMPT_V0)
            self.assertEqual(request.call_count, 2)  # Different co-batch context.
            self.products.loc[1, 'description'] = 'changed description'
            second = tag_llm.generate(self.products.iloc[:2], tag_llm.PROMPT_V0)
            self.assertNotEqual(first[0]['request_key'], second[0]['request_key'])
            self.assertEqual(request.call_count, 3)

    def test_incomplete_batch_response_is_not_cached_as_success(self):
        with patch.object(tag_llm, '_request', return_value='{"items": []}') as request, patch.object(cache, 'implementation', return_value='test-code'):
            tag_llm.generate(self.products, tag_llm.PROMPT_V0)
            tag_llm.generate(self.products, tag_llm.PROMPT_V0)
            self.assertEqual(request.call_count, 2)
            self.assertEqual(list(tag_llm.root().glob('requests/*/response.json')), [])

    def test_batch_dependency_invalidation_preserves_unrelated_tags(self):
        with patch.object(tag_llm, '_request', side_effect=self.tag_response), patch.object(cache, 'implementation', return_value='test-code'), patch.object(tag_llm, 'product_inputs', side_effect=lambda: self.products):
            items = tag_llm.generate(self.products.iloc[:2], tag_llm.PROMPT_V0)
            items += tag_llm.generate(self.products.iloc[2:], tag_llm.PROMPT_V0)
            pid = tag_llm.prompt_id(tag_llm.PROMPT_V0)
            folder = tag_llm.root() / pid
            folder.mkdir()
            (folder / 'tags.jsonl').write_text(''.join(json.dumps(x) + '\n' for x in items))
            self.assertEqual(set(tag_llm.read_tags(pid)), {'a', 'b', 'c'})
            self.products.loc[0, 'description'] = 'changed'
            self.assertEqual(set(tag_llm.read_tags(pid)), {'c'})
            with patch.dict(os.environ, {'TAG_MODEL_REVISION': 'tags-v2'}):
                self.assertEqual(tag_llm.read_tags(pid), {})

    def test_legacy_tag_records_are_not_reused(self):
        folder = tag_llm.root() / 'old'
        folder.mkdir()
        (folder / 'tags.jsonl').write_text('{"product_code":"a","tags":["old"]}\n')
        with patch.object(tag_llm, 'product_inputs', return_value=self.products):
            self.assertEqual(tag_llm.read_tags('old'), {})

    def test_embedding_revision_invalidates_only_embedding_cache(self):
        with patch.object(feature_embed, '_request', return_value=[[1., 0.], [0., 1.]]) as request, patch.object(cache, 'implementation', return_value='test-code'):
            pid = tag_llm.prompt_id('prompt')
            first = feature_embed.embed_list(['a', 'b'])
            np.testing.assert_equal(first, feature_embed.embed_list(['a', 'b']))
            self.assertEqual(request.call_count, 1)
            feature_embed._cache.clear()  # Disk hit, not just process memory.
            np.testing.assert_equal(first, feature_embed.embed_list(['a', 'b']))
            self.assertEqual(request.call_count, 1)
            with patch.dict(os.environ, {'TAG_ANALYSIS_MODEL_REVISION': 'analysis-v2'}):
                feature_embed.embed_list(['a', 'b'])
                self.assertEqual(request.call_count, 1)
            with patch.dict(os.environ, {'FEATURE_EMB_MODEL_REVISION': 'embed-v2'}):
                feature_embed.embed_list(['a', 'b'])
                self.assertEqual(request.call_count, 2)
                self.assertEqual(pid, tag_llm.prompt_id('prompt'))

    def test_embedding_response_order_is_respected(self):
        response = Mock()
        response.json.return_value = {'data': [{'index': 1, 'embedding': [0, 1]}, {'index': 0, 'embedding': [1, 0]}]}
        with patch.object(requests, 'post', return_value=response):
            self.assertEqual(feature_embed._request(['a', 'b']), [[1, 0], [0, 1]])
            response.json.return_value = {'data': [{'index': 0, 'embedding': [1, 0]}]}
            with self.assertRaises(ValueError):
                feature_embed._request(['a', 'b'])

    def test_analysis_input_model_schema_and_settings_control_reuse(self):
        answer = {'thinking': '', 'output': {'ok': True}}
        with patch.object(steps, '_request', return_value=answer) as request, patch.object(cache, 'implementation', return_value='test-code'):
            args = (self.folder, 'r1_case', 'instruction', 'material', {'type': 'object'})
            steps.call(*args)
            steps.call(*args)
            self.assertEqual(request.call_count, 1)
            with patch.dict(os.environ, {'TAG_MODEL_REVISION': 'tags-v2', 'FEATURE_EMB_MODEL_REVISION': 'embed-v2'}):
                steps.call(*args)
                self.assertEqual(request.call_count, 1)
            steps.call(self.folder, 'r1_case', 'instruction changed', 'material', {'type': 'object'})
            steps.call(*args, max_tokens=100)
            with patch.dict(os.environ, {'TAG_ANALYSIS_MODEL_REVISION': 'analysis-v2'}):
                steps.call(*args)
            self.assertEqual(request.call_count, 4)

    def test_fixed_score_uses_vectors_and_task_not_prompt_or_upstream_model(self):
        task = {'articles': ['a', 'b', 'c'], 'rows': {'customer': (np.array([0]), np.array([1]), np.array([False, False, True]))}}
        vectors = np.array([[1., 0.], [1., 0.], [0., 1.]], dtype=np.float32)
        with patch.object(fixed_eval, '_set_dir', return_value=self.folder / 'eval'), patch.object(fixed_eval, 'make_set', return_value={'codes': ['a', 'b', 'c']}), patch.object(tag_llm, 'make_features', return_value=None), patch.object(fixed_eval, 'item_vectors', side_effect=lambda _: vectors.copy()), patch.object(fixed_eval, 'load_task', side_effect=lambda: task):
            first = fixed_eval.evaluate('prompt')
            self.assertEqual(first.iloc[0], 1.)
            pd.testing.assert_series_equal(first, fixed_eval.evaluate('another prompt with identical vectors'))
            self.assertEqual(len(list(self.folder.glob('eval/scores/*/per_customer.csv'))), 1)
            vectors[1] = [-1., 0.]
            self.assertEqual(fixed_eval.evaluate('prompt').iloc[0], 0.)
            self.assertEqual(len(list(self.folder.glob('eval/scores/*/per_customer.csv'))), 2)
            task['rows']['other'] = task['rows']['customer']
            self.assertEqual(len(fixed_eval.evaluate('prompt')), 2)
            self.assertEqual(len(list(self.folder.glob('eval/scores/*/per_customer.csv'))), 3)

    def test_frame_identity_ignores_storage_and_order_but_not_content(self):
        self.assertEqual(cache.frame_digest(self.products), cache.frame_digest(self.products.iloc[::-1]))
        changed = self.products.copy()
        changed.loc[0, 'description'] = 'changed'
        self.assertNotEqual(cache.frame_digest(self.products), cache.frame_digest(changed))

    def test_source_input_changes_without_manual_dataset_version(self):
        source = config.source_dir()
        source.mkdir()
        articles = self.products.drop(columns='noun_chunks').assign(article_id=['a', 'b', 'c'], studio='studio')
        articles.to_parquet(source / 'articles.parquet')
        pd.DataFrame({'article_id': ['a', 'b', 'c']}).to_parquet(source / 'transactions.parquet')
        with patch.object(tag_llm, 'noun_chunks', side_effect=lambda texts: [[t] for t in texts]), patch.object(cache, 'implementation', return_value='test-code'):
            before = tag_llm.product_inputs()
            pd.testing.assert_frame_equal(before, tag_llm.product_inputs())
            articles.loc[0, 'description'] = 'new description'
            articles.to_parquet(source / 'articles.parquet')
            after = tag_llm.product_inputs()
            self.assertEqual(after.loc[0, 'description'], 'new description')
            self.assertEqual(len(list(tag_llm.root().glob('inputs/*/inputs.parquet'))), 2)

    def test_local_auth_remains_present(self):
        response = Mock()
        response.json.return_value = {'choices': [{'message': {'content': 'ok'}}]}
        with patch.object(tag_llm, 'USE_OPENAI', False), patch.dict(os.environ, {'TAG_LOCAL_API_KEY': 'test-local'}), patch.object(requests, 'post', return_value=response) as post:
            self.assertEqual(tag_llm._request('message', 1), 'ok')
            self.assertEqual(post.call_args.kwargs['headers'], {'Authorization': 'Bearer test-local'})

    def test_small_pipeline_keeps_tags_when_only_embedding_or_analysis_changes(self):
        from contextlib import ExitStack, redirect_stdout
        import hashlib
        import io

        def fake_chunks(texts):
            return [[text] for text in texts]

        source = config.source_dir()
        source.mkdir()
        codes = [f'p{i}' for i in range(8)]
        articles = pd.DataFrame([dict(article_id=c, product_code=c, title='title ' + c,
                                     genre='drama', category='Movies', media_format='DVD', age_rating='G',
                                     studio='studio', description='description ' + c) for c in codes])
        articles.to_parquet(source / 'articles.parquet')
        purchases = []
        for customer in range(14):
            for offset in range(5):
                purchases.append(dict(customer_id=f'u{customer:02}', article_id=codes[(customer + offset) % 8],
                                      date=pd.Timestamp('2015-06-01')))
        pd.DataFrame(purchases).to_parquet(source / 'transactions.parquet')
        counts = {'tags': 0, 'embedding': 0}

        def post(url, **kwargs):
            body = kwargs['json']
            response = Mock()
            if 'input' in body:
                counts['embedding'] += 1
                revision = os.environ['FEATURE_EMB_MODEL_REVISION']
                vectors = [list(hashlib.sha256((revision + text).encode()).digest()[:4]) for text in body['input']]
                response.json.return_value = {'data': [{'index': i, 'embedding': v} for i, v in enumerate(vectors)]}
            else:
                counts['tags'] += 1
                answer = self.tag_response(body['messages'][0]['content'], 0)
                response.json.return_value = {'choices': [{'message': {'content': answer}}]}
            return response

        with ExitStack() as stack, redirect_stdout(io.StringIO()):
            for module, name, value in [
                (rec, 'N_CUSTOMERS', 8), (rec, 'TOP_K', 3),
                (devsets, 'DEV_1000', 'c1_p8_s7'), (devsets, 'DEV_A', 'c1_p8_s8_xc1_p8_s7'),
                (devsets, 'DEV_C', 'c1_p8_s9'),
                (devsets, 'DEV_1000_SPEC', {'n_cust': 1, 'n_codes': 8, 'seed': 7}),
                (devsets, 'A_SPEC', {'n_cust': 1, 'n_codes': 8, 'seed': 8, 'exclude_devs': ('c1_p8_s7',)}),
                (devsets, 'C_SPEC', {'n_cust': 1, 'n_codes': 8, 'seed': 9}),
                (auc_eval, 'N_CUSTOMERS', 2), (auc_eval, 'N_NEGATIVES', 8),
                (auc_eval, 'EXCLUDED_DEVS', ('c1_p8_s7', 'c1_p8_s8_xc1_p8_s7')),
                (fixed_eval, 'N_PRODUCTS', 8),
                (fixed_eval, 'EXCLUDED_DEVS', ('c1_p8_s8_xc1_p8_s7', 'c1_p8_s9')),
                (tag_llm, 'noun_chunks', fake_chunks), (feature_baseline_v1, 'noun_chunks', fake_chunks),
            ]:
                stack.enter_context(patch.object(module, name, value))
            stack.enter_context(patch.object(requests, 'post', side_effect=post))
            dev.make_dev(**devsets.DEV_1000_SPEC)
            dev.make_dev(**devsets.C_SPEC)
            dev.make_dev(**devsets.A_SPEC)
            prompt = tag_llm.PROMPT_V0
            first = fixed_eval.evaluate(prompt)
            self.assertGreater(len(first), 0)
            after_first = counts.copy()
            pd.testing.assert_series_equal(first, fixed_eval.evaluate(prompt))
            self.assertEqual(counts, after_first)
            with patch.dict(os.environ, {'TAG_ANALYSIS_MODEL_REVISION': 'analysis-v2'}):
                pd.testing.assert_series_equal(first, fixed_eval.evaluate(prompt))
                self.assertEqual(counts, after_first)
            pid = tag_llm.prompt_id(prompt)
            devsets.ensure_ranked(pid)
            with patch.dict(os.environ, {'FEATURE_EMB_MODEL_REVISION': 'embed-v2'}):
                fixed_eval.evaluate(prompt)
                self.assertEqual(counts['tags'], after_first['tags'])
                self.assertGreater(counts['embedding'], after_first['embedding'])
                self.assertEqual(len(list(fixed_eval._set_dir().glob('scores/*/per_customer.csv'))), 2)
                devsets.ensure_ranked(pid)
                self.assertEqual(len(list((dev.dev_dir(devsets.DEV_A) / pid).glob('ranks/*/truth_table.parquet'))), 2)
            final = auc_eval.evaluate(prompt)
            pd.testing.assert_series_equal(final, auc_eval.evaluate(prompt))
            baseline = auc_eval.evaluate(None)
            self.assertEqual(len(final), len(baseline))
            articles.loc[0, 'description'] = 'updated description p0'
            articles.to_parquet(source / 'articles.parquet')
            fixed_eval.evaluate(prompt)
            self.assertGreater(counts['tags'], after_first['tags'])
            self.assertEqual(tag_llm.read_tags(pid)['p0'], ['tag updated description p0'])



if __name__ == '__main__':
    unittest.main()
