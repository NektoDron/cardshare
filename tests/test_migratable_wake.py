import unittest
from fakes import FakeHost, TmpDir, model, two_card_config
from cardshare.arbiter import Arbiter, ArbiterError


class MigratableWake(unittest.TestCase):
    def test_wake_uses_free_card_without_stopping_neighbor(self):
        tmp = TmpDir()
        self.addCleanup(tmp.cleanup)
        cfg = two_card_config(tmp.path, {
            'parked': model(9300, gpus=[0, 1], sleep={'migratable': True}),
            'neighbor': model(9400, gpus=[0]),
        })
        host = FakeHost(cfg)
        arb = Arbiter(cfg, host, say=lambda _: None)
        arb.up('parked', card=0)
        arb.sleep_model('parked')
        arb.up('neighbor')
        host.calls.clear()
        original_http = host.http
        bodies = []

        def http(method, url, **kw):
            if method == 'GET' and url.endswith('/v1/status'):
                return 200, {'sleep_migratable': True, 'gpu_ids': [0], 'asleep': True}
            if method == 'POST' and url.endswith('/wake'):
                bodies.append(kw.get('body'))
            response = original_http(method, url, **kw)
            if method == "POST" and url.endswith("/wake"):
                return 200, {"gpu": 1}
            return response

        host.http = http
        arb.up('parked')
        state = arb.load_state()['models']
        self.assertEqual(state['parked']['cards'], ['1'])
        self.assertEqual(state['neighbor']['cards'], ['0'])
        self.assertEqual(bodies, [{'gpu': 1}])
        self.assertFalse(any(action == 'stop' and 'neighbor' in unit for action, unit in host.calls))

    def test_refused_migration_preserves_sleeper_and_neighbor(self):
        for status in (409, 422):
            with self.subTest(status=status):
                tmp = TmpDir()
                self.addCleanup(tmp.cleanup)
                cfg = two_card_config(tmp.path, {
                    'parked': model(9300, gpus=[0, 1], sleep={'migratable': True}),
                    'neighbor': model(9400, gpus=[0]),
                })
                host = FakeHost(cfg)
                arb = Arbiter(cfg, host, say=lambda _: None)
                arb.up('parked', card=0)
                arb.sleep_model('parked')
                arb.up('neighbor')
                before = arb.load_state()['models']['parked'].copy()
                original_http = host.http

                def http(method, url, **kw):
                    if method == 'GET' and url.endswith('/v1/status'):
                        return 200, {'sleep_migratable': True, 'gpu_ids': [0], 'asleep': True}
                    if method == 'POST' and url.endswith('/wake'):
                        return status, {'error': 'migration refused'}
                    return original_http(method, url, **kw)

                host.http = http
                with self.assertRaises(ArbiterError):
                    arb.up('parked')
                state = arb.load_state()['models']
                self.assertEqual(state['parked'], before)
                self.assertFalse(state['neighbor'].get('asleep', False))
                self.assertTrue(host.units['bg1.service'])

    def test_legacy_same_card_wake_has_empty_body(self):
        tmp = TmpDir()
        self.addCleanup(tmp.cleanup)
        cfg = two_card_config(tmp.path, {'parked': model(9300, gpus=[0], sleep=True)})
        host = FakeHost(cfg)
        arb = Arbiter(cfg, host, say=lambda _: None)
        arb.up('parked')
        arb.sleep_model('parked')
        original_http = host.http
        bodies = []

        def http(method, url, **kw):
            if method == 'POST' and url.endswith('/wake'):
                bodies.append(kw.get('body'))
            return original_http(method, url, **kw)

        host.http = http
        arb.up('parked')
        self.assertEqual(bodies, [{}])
        self.assertEqual(arb.load_state()['models']['parked']['cards'], ['0'])

    def test_old_backend_keeps_same_card_handoff(self):
        tmp = TmpDir()
        self.addCleanup(tmp.cleanup)
        cfg = two_card_config(tmp.path, {
            "parked": model(9300, gpus=[0, 1], sleep={"migratable":True, "on_switch":True}),
            "neighbor": model(9400, gpus=[0], sleep={"on_switch":True}),
        })
        host = FakeHost(cfg)
        arb = Arbiter(cfg, host, say=lambda _: None)
        arb.up("parked", card=0)
        arb.sleep_model("parked")
        arb.up("neighbor")
        host.advance(60)
        original_http = host.http
        bodies = []

        def http(method, url, **kw):
            if method == "GET" and url.endswith("/v1/status"):
                return 200, {"asleep": True}
            if method == "POST" and url.endswith("/wake"):
                bodies.append(kw.get("body"))
            return original_http(method, url, **kw)

        host.http = http
        arb.up("parked")
        self.assertEqual(bodies, [{}])
        states = arb.load_state()["models"]
        self.assertEqual(states["parked"]["cards"], ["0"])
        self.assertTrue(states["neighbor"]["asleep"])
