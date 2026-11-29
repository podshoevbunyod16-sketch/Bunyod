"""Thread-controlled tests of task state; no training or remote services."""
import threading
from modelforge.core.runtime import ModelForgeCore


def test_cancellation_is_not_terminal_until_worker_acknowledges(tmp_path):
    core = ModelForgeCore(home_dir=tmp_path)
    started, release = threading.Event(), threading.Event()
    try:
        def work(ctx):
            started.set()
            assert release.wait(5)
            ctx.report('still cleaning up', .5)
            ctx.check_cancelled()
            return {}
        task = core.tasks.submit('test', 'synthetic', work)
        assert started.wait(5)
        pending = core.tasks.cancel(task.id)
        assert pending.status == 'running' and pending.stage == 'cancelling'
        assert core.tasks.get_task(task.id).status == 'running'
        release.set()
        finished = core.tasks.wait_for(task.id, timeout=5)
        assert finished.status == finished.stage == 'cancelled'
    finally:
        release.set()
        core.shutdown()


def test_non_cooperative_completed_task_is_not_falsely_cancelled(tmp_path):
    core = ModelForgeCore(home_dir=tmp_path)
    started, release = threading.Event(), threading.Event()
    try:
        def work(ctx):
            started.set()
            assert release.wait(5)
            return {'actual': 'completed'}
        task = core.tasks.submit('test', 'synthetic', work)
        assert started.wait(5)
        assert core.tasks.cancel(task.id).stage == 'cancelling'
        release.set()
        finished = core.tasks.wait_for(task.id, timeout=5)
        assert finished.status == 'completed' and finished.result == {'actual': 'completed'}
        assert core.tasks.cancel(task.id).status == 'completed'
    finally:
        release.set()
        core.shutdown()


def test_queued_cancellation_never_starts_job(tmp_path):
    from modelforge.core.task_manager import TaskManager
    core = ModelForgeCore(home_dir=tmp_path)
    manager = TaskManager(core.db, core.events, max_workers=1)
    started, release = threading.Event(), threading.Event()
    called = threading.Event()
    try:
        def block(ctx):
            started.set()
            assert release.wait(5)
            return {}
        first = manager.submit('test', 'block', block)
        assert started.wait(5)
        second = manager.submit('test', 'queued', lambda ctx: called.set())
        result = manager.cancel(second.id)
        assert result.status == 'queued' and result.stage == 'cancelling'
        release.set()
        assert manager.wait_for(first.id, 5).status == 'completed'
        assert manager.wait_for(second.id, 5).status == 'cancelled'
        assert not called.is_set()
    finally:
        release.set()
        manager.shutdown()
        core.shutdown()
