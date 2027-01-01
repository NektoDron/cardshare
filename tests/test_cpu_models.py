"""CPU backend lifecycle shares the gateway and never acquires or evicts a GPU."""
import unittest
from unittest.mock import patch

from fakes import FakeHost, TmpDir, model, two_card_config
from cardshare.activity import write_lease
from cardshare.arbiter import Arbiter, ArbiterError, NoRoom, StartFailed
from cardshare.config import ConfigError


def cpu(port=9300, **options):
    value = model(port, **options)
    value['gpus'] = 'cpu'
    return value


class CPUModels(unittest.TestCase):
    def setUp(self):
        self.tmp = TmpDir()
        self.addCleanup(self.tmp.cleanup)
        self.cfg = two_card_config(self.tmp.path, {
            'gpu': model(9301, 'big', 'all'),
            'cpu': cpu(9300, env={'CUDA_VISIBLE_DEVICES': '0,1'}),
            'cpu2': cpu(9302),
        })
        self.host = FakeHost(self.cfg)
        self.host.units.update({'bg0.service': True, 'bg1.service': True})
        self.arb = Arbiter(self.cfg, self.host, say=lambda _: None)

    def test_cpu_runs_alongside_busy_gpu_and_survives_reload(self):
        self.arb.up('gpu')
        self.host.busy_models.add('gpu')
        gpu_before = self.arb.load_state()['models']['gpu'].copy()
        calls = len(self.host.calls)
        result = self.arb.up('cpu')
        self.assertEqual(result['cards'], [])
        self.assertEqual(result['evicted'], [])
        self.assertEqual(self.host.calls[calls:], [('start', 'cardshare-cpu.service')])
        self.assertEqual(self.host.env_of['cardshare-cpu.service']['CUDA_VISIBLE_DEVICES'], '')
        self.assertEqual(self.arb.load_state()['models']['gpu'], gpu_before)
        self.assertEqual(self.arb.occupied(self.arb.load_state()), {'0': 'gpu', '1': 'gpu'})
        self.assertTrue(Arbiter(self.cfg, self.host, say=lambda _: None).up('cpu')['already'])
        calls = len(self.host.calls)
        self.arb.down('cpu')
        self.assertEqual(self.host.calls[calls:], [('stop', 'cardshare-cpu.service')])
        self.assertEqual(self.arb.load_state()['models']['gpu'], gpu_before)

    def test_cpu_preserves_background_and_does_not_query_gpu(self):
        with patch.object(self.host, 'gpu_used_mib', side_effect=AssertionError('GPU query')):
            self.arb.up('cpu')
            self.arb.up('cpu2')
            self.arb.down('cpu')
        self.assertTrue(self.host.units['bg0.service'])
        self.assertTrue(self.host.units['bg1.service'])
        self.assertEqual(self.arb.load_state()['models']['cpu2']['cards'], [])

    def test_explicit_card_rejected_even_when_already_running(self):
        for running in (False, True):
            if running:
                self.arb.up('cpu')
            calls = len(self.host.calls)
            with self.assertRaisesRegex(ArbiterError, 'CPU-only'):
                self.arb.up('cpu', card='0')
            self.assertEqual(len(self.host.calls), calls)

    def test_cpu_idle_gc_respects_inflight_lease(self):
        self.arb.up('cpu')
        self.host.advance(181)
        write_lease(self.cfg.run_dir, 'cpu', 1, self.host.now(), self.host.now())
        self.arb.gc()
        self.assertIn('cpu', self.arb.load_state()['models'])
        write_lease(self.cfg.run_dir, 'cpu', 0, self.host.now()-181, self.host.now())
        self.host.advance(181)
        self.arb.gc()
        self.assertNotIn('cpu', self.arb.load_state()['models'])
        self.assertTrue(self.host.units['bg0.service'])
        self.assertTrue(self.host.units['bg1.service'])

    def test_gpu_port_collision_refused_even_when_gpu_idle(self):
        self.arb.up('gpu')
        self.cfg.models['cpu'].ports = self.cfg.models['gpu'].ports.copy()
        self.host.advance(600)
        calls = len(self.host.calls)
        with self.assertRaises(NoRoom):
            self.arb.up('cpu', preempt=True)
        self.assertEqual(len(self.host.calls), calls)
        self.assertIn('gpu', self.arb.load_state()['models'])

    def test_host_memory_limit_cannot_evict_gpu_for_cpu(self):
        self.cfg.host_mem_limit_gib = 10
        self.cfg.models['gpu'].host_mem_gib = 8
        self.cfg.models['cpu'].host_mem_gib = 8
        self.arb.up('gpu')
        self.host.advance(600)
        calls = len(self.host.calls)
        with self.assertRaises(NoRoom):
            self.arb.up('cpu', preempt=True)
        self.assertEqual(len(self.host.calls), calls)
        self.assertIn('gpu', self.arb.load_state()['models'])

    def test_cpu_big_does_not_consume_gpu_big_quota(self):
        self.cfg.max_big = 1
        self.cfg.models['cpu'].klass = 'big'
        self.arb.up('gpu')
        self.arb.up('cpu')
        self.assertEqual(set(self.arb.load_state()['models']), {'gpu', 'cpu'})

    def test_failed_cpu_start_preserves_background(self):
        self.host.start_fails.add('cpu')
        with self.assertRaises(StartFailed):
            self.arb.up('cpu')
        self.assertNotIn('cpu', self.arb.load_state()['models'])
        self.assertTrue(self.host.units['bg0.service'])
        self.assertTrue(self.host.units['bg1.service'])

    def test_empty_gpu_list_is_still_invalid(self):
        raw = cpu()
        raw['gpus'] = []
        with self.assertRaises(ConfigError):
            two_card_config(self.tmp.path, {'bad': raw})

# Use the same HTTP fixture as the existing gateway suite.
from test_gateway import GatewayBase


class CPUGateway(GatewayBase):
    async def test_cold_request_starts_cpu_backend_and_reuses_it(self):
        model_cfg = self.cfg.models['smallA']
        model_cfg.gpus = []
        model_cfg.env['CUDA_VISIBLE_DEVICES'] = ''
        self.host.busy_models.add('bigA')
        first = await self.chat('bigA')
        self.assertEqual(first.status, 200)
        await first.read()
        gpu_before = self.state()['models']['bigA'].copy()
        for _ in range(2):
            response = await self.chat('smallA')
            self.assertEqual(response.status, 200)
            self.assertEqual((await response.json())['choices'][0]['message']['content'], 'hi from smallA')
        self.assertEqual(self.state()['models']['smallA']['cards'], [])
        self.assertEqual(self.state()['models']['bigA'], gpu_before)
        self.assertEqual(self.starts('smallA'), 1)
        self.assertTrue(self.host.units['bg1.service'])
        catalog = await self.client.get('/v1/models')
        entry = next(m for m in (await catalog.json())['data'] if m['id'] == 'smallA')
        self.assertEqual(entry['cardshare']['gpus'], [])


if __name__ == "__main__":
    unittest.main()
