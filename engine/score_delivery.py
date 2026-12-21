"""Resolve page transitions and ownership checks for temporary score renders."""
from copy import deepcopy

from native.isolated_audio import IsolatedAudioRecoveryError, _queue_settings
from native.state import check


class _RecoveryProject:
    """The shared restore helper guards setters, but also polls the page-opening mode getter."""

    def __init__(self, view, allowed_presets):
        self.view = view
        self.allowed_presets = allowed_presets

    def __getattr__(self, name):
        return getattr(self.view.project, name)

    def GetCurrentRenderMode(self):
        return self.view.render_mode()

    def LoadRenderPreset(self, name):
        if self.allowed_presets is not None and name not in self.allowed_presets:
            self.view.stop(RuntimeError('内置交付预设不可用，未载入其他用户预设'))
        return self.view.project.LoadRenderPreset(name)


class DeliveryView:
    """One owner, one active page, and at most one outstanding OpenPage.

    Missing handles never authorize a write. A different positive identity
    latches a conflict, even if the next SDK read returns the original value.
    """

    def __init__(self, app, project, timeline, identity, clock):
        self.app, self.project = app, project
        self.uid = timeline.GetUniqueId()
        self.identity = identity
        self.clock = clock
        self.queue = None
        self.page = self.previous = None
        self.settled_at = None
        self.interrupted = None
        self.hidden_job = None
        self.phase = '进入参考渲染'

    def stop(self, error):
        if self.interrupted is None:
            self.interrupted = f'{self.phase} · {error}'
        raise IsolatedAudioRecoveryError(self.interrupted) from error

    def _idle(self):
        running = self.project.IsRenderingInProgress()
        check(running is not None and not running, '达芬奇仍在渲染或无法核实渲染状态')
        if self.queue is not None:
            check(_queue_settings(self.project) == self.queue, '达芬奇渲染队列与提取前不符')

    def poll_render(self, job_id, signature):
        return self.read(render_job=(job_id, signature))

    def read(self, *, idle=False, switching=False, stable=False, render_job=None):
        """Do not require an idle queue while an owned job is rendering."""
        if self.interrupted:
            raise IsolatedAudioRecoveryError(self.interrupted)
        started = self.clock.monotonic()
        attempts = hits = 0
        trace = []
        target = self.page
        # Only the two endpoints of our own transition may be out of order.
        # While settling, never issue another navigation or a setter.
        previous = self.previous if switching or (self.settled_at is not None
                    and started - self.settled_at < .8) else None
        needed = 3 if switching else 2 if stable else 1
        try:
            while True:
                observed = self.app.GetCurrentPage()
                active = self.project.GetCurrentTimeline()
                uid = active.GetUniqueId() if active else None
                if uid not in (None, ''):
                    check(uid == self.uid, '达芬奇当前时间线已切换')
                    self.identity()
                known = isinstance(observed, str) and bool(observed.strip())
                if known and target is None:
                    target = observed
                ready = known and observed == target and bool(uid)
                if known and observed != target and observed != previous:
                    raise RuntimeError(f'达芬奇当前页面已切换（预期 {target}，读到 {observed}）')
                if render_job is not None:
                    job_id, signature = render_job
                    check(target == 'deliver' and self.queue is not None and job_id not in self.queue
                          and _queue_settings(self.project) == {**self.queue, job_id: signature},
                          '达芬奇渲染任务或队列已变动')
                    # Resolve can hide the entire page for the duration of
                    # rendering. A blank page permits only polling the verified
                    # job, never loading a preset, deleting a job or navigating.
                    if not known and uid:
                        status = (self.project.GetRenderJobStatus(job_id) or {}).get('JobStatus')
                        # The modal can cover queue startup and finalization too.
                        # The native timeout and cancellation checks still run.
                        if status in ('Ready', 'Rendering', 'Complete'):
                            check(not any((self.project.GetRenderJobStatus(other) or {}).get('JobStatus') == 'Rendering'
                                          for other in self.queue), '达芬奇已开始其他渲染')
                            if self.hidden_job != job_id:
                                self.hidden_job = job_id
                                print(f'配乐参考 · 渲染期间页面暂不可见，已核对本次任务（{status}）和原队列', flush=True)
                            return active
                if idle and ready:
                    self._idle()
                if not ready:
                    needed = max(needed, 2)
                hits = hits + 1 if ready else 0
                sample = (observed if known else '空页面') + ('' if uid else '/时间线未就绪')
                if not trace or sample != trace[-1]:
                    trace.append(sample)
                attempts += 1
                elapsed = self.clock.monotonic() - started
                if hits >= needed:
                    if self.page is None:
                        self.page = target
                    if switching:
                        self.settled_at = self.clock.monotonic()
                    if attempts > needed or len(trace)>1:
                        print(f'配乐参考 · {self.phase} · 等待 {elapsed:.2f} 秒后稳定在 {target}，'
                              f'读回 {" → ".join(trace[-8:])}', flush=True)
                    return active
                if elapsed >= 3.0:
                    description = ('当前页面已切换或未就绪' if known and observed!=target
                                   else '页面或时间线尚未就绪')
                    raise RuntimeError(f'达芬奇{description}（预期 {target or "原页面"}，'
                                       f'等待 {elapsed:.2f} 秒，读回 {" → ".join(trace[-8:])}）')
                self.clock.sleep(.05)
        except Exception as error:
            self.stop(error)

    def begin(self):
        check(self.uid, '无法核实配乐时间线身份')
        active = self.read(idle=True, stable=True)
        try:
            self.queue = deepcopy(_queue_settings(self.project))
        except Exception as error:
            self.stop(error)
        return active

    def idle(self):
        return self.read(idle=True)

    def render_mode(self):
        # Resolve can open Deliver implicitly on this getter. Guard every
        # invocation, including each poll in the shared recovery routine.
        check(self.page == 'deliver', '只能在交付页读取渲染模式')
        self.idle()
        mode = self.project.GetCurrentRenderMode()
        self.idle()
        return mode

    def recovery_project(self, allowed_presets=None):
        self.confirmed_idle()
        return _RecoveryProject(self, allowed_presets)

    def move(self, target):
        """An acknowledged request is not proof of the active view."""
        self.phase = f'切换到 {target}'
        active = self.idle()
        if target == self.page:
            return active
        self.previous, self.page = self.page, target
        self.settled_at = None
        try:
            check(self.app.OpenPage(target), f'达芬奇拒绝打开 {target} 页面')
        except Exception as error:
            self.stop(error)
        return self.read(idle=True, switching=True)

    def confirmed_idle(self, position=None):
        # After a positive page binding the previous page is no longer a
        # permitted reply. A manual move must latch even if it is brief.
        self.settled_at = None
        current = self.idle()
        if position is None:
            return current
        try:
            observed = current.GetCurrentTimecode()
            check(observed == position,
                  f'核对交付配置期间播放头已变化（原位置 {position!r}，实际 {observed!r}）')
        except Exception as error:
            self.stop(error)
        return self.idle()

    def seek_guard(self):
        return self.confirmed_idle()
