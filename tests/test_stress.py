"""Random timing: the agent must always finish once the screen settles."""
import asyncio
import random

import numpy as np

from rtagent.execute import Executor
from rtagent.infer import InferConfig, InferLoop
from rtagent.observe import ObserveConfig, Observer
from rtagent.provider import MockProvider
from rtagent.state import AgentState
from test_loops import DONE, World, click, outcomes, refuse
from test_units import screen


async def one(seed):
    rng = random.Random(seed)
    s, w = AgentState(), World(screen((300, 300, "Save")))
    model = MockProvider(lambda r: [click(), DONE], rng.uniform(0, .02), rng.uniform(0, .003))
    cfg = InferConfig(calls_per_min=10**6, partial_debounce_s=.005, settle_s=.002)
    loops = [Observer(s, w.capture, ObserveConfig(fps=120)), InferLoop(s, model, cfg),
             Executor(s, w, w.capture, refuse, dry_run=False)]
    tasks = [asyncio.create_task(x.run()) for x in loops]
    try:
        noise = np.random.default_rng(seed)
        for i in range(rng.randint(2, 8)):  # the target itself flickers; words keep changing
            img = screen((300, 300, "Save"))
            img[280:320, 260:340] = noise.integers(0, 255, (40, 80, 3), np.uint8)
            w.img = img
            if rng.random() < .5:
                s.set_instruction(f"click save {i}", rng.random() < .5)
            await asyncio.sleep(rng.uniform(0, .02))
        w.img = screen((300, 300, "Save"))
        s.set_instruction("click save please", True)
        version = s.intent_version
        try:
            async with asyncio.timeout(5):
                while s.finished_version != version:
                    await asyncio.sleep(.005)
        except TimeoutError:
            raise AssertionError(f"seed {seed} stalled: {s.events[-6:]}")
        assert w.actions and outcomes(s).count("done") >= 1
        assert not any(t.done() for t in tasks)
    finally:
        for t in tasks:
            t.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)


def test_never_stalls_under_random_timing(first=0, count=40):
    async def go():
        for start in range(first, first + count, 10):
            await asyncio.gather(*(one(i) for i in range(start, start + 10)))
    asyncio.run(go())
