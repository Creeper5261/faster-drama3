"""Local-only controls for a workspace that owns its inference pool."""

from contextlib import contextmanager, ExitStack
from pathlib import Path
from threading import Lock

from .models import ARTIFACTS, resolve_model
from .pool import Busy
from ._protocol import Problem


class Workspace:
    def __init__(self, args, stack, open_pool, prepare):
        self.args = args.copy()
        self.stack = stack
        self.open_pool = open_pool
        self.prepare = prepare
        self.lock = Lock()
        self.users = 0
        self.changing = False
        initial = Path(resolve_model(args["model"])).resolve()
        self.initial = initial
        self.picked = {}
        self.scan()
        self.selection = dict(model=initial.name, device=args["device"], vram=args["vram_mib"],
                              parallel=0 if args.get("elastic") else args["sessions"],
                              positions=args["positions"])

    def scan(self):
        initial = self.initial
        models = {initial.name: str(initial), **self.picked}
        for artifact in ARTIFACTS.values():
            try:
                registered = Path(resolve_model(artifact.name))
            except (ValueError, OSError):
                registered = initial.parent / artifact.file
            for path in (initial.parent / artifact.file, registered):
                if path.is_file() and path.stat().st_size == artifact.size:
                    models.setdefault(artifact.file, str(path.resolve()))
                    break
        self.models = models
        return {"models": list(models)}

    def cpu_fallback(self):
        self.args.pop("elastic", None)
        self.args.update(device="cpu", sessions=1, idle_s=None, vram_mib=0, compact_tower=False)
        self.selection.update(device="cpu", parallel=1, vram=0)
        return self.args.copy()

    @contextmanager
    def use(self, change=False):
        # Include request parsing and admission, so no lane can be handed out
        # between the idle check and the pool swap.
        with self.lock:
            if self.changing or (change and self.users):
                raise Busy("请等当前任务完成后再切换")
            self.changing = change
            self.users += 1
        try:
            yield
        finally:
            with self.lock:
                self.users -= 1
                if change:
                    self.changing = False

    def info(self, pool):
        return dict(**self.selection, models=list(self.models), elastic=pool._elastic)

    def apply(self, server, body):
        pool = server.pool
        if body == {"action": "pick_model"}:
            from ._portable import choose_file
            path = choose_file()
            if path is None:
                return {"cancelled": True}
            with self.lock:
                key = path.name
                if self.models.get(key, str(path)) != str(path):
                    key = str(path)
                self.picked[key] = self.models[key] = str(path)
                return dict(models=list(self.models), selected=key)
        if body == {"action": "open_models"}:
            import os
            if os.name != "nt":
                raise Problem("请手动打开模型目录")
            try:
                os.startfile(str(Path(self.models[self.selection["model"]]).parent))
            except OSError as exc:
                raise Problem("无法打开模型目录") from exc
            return {"opened": True}
        if body in ({"action": "autotune"}, {"action": "reset_tuning"}):
            from ._autotune import calibrate, DEFAULT
            with self.use(change=True), ExitStack() as borrowed:
                if pool is not server.pool or pool.capacity not in (1, 2):
                    raise Busy("请先选择单路或双路引擎")
                if pool.placement.device != "cuda" or not 0 < pool.placement.slots < 256:
                    raise Problem("自动优化适用于部分专家驻留显存的 CUDA 引擎")
                lanes = [borrowed.enter_context(pool.reserve()) for _ in range(pool.capacity)]
                if len(lanes) != pool.capacity:
                    raise Busy("并行数已变化，请重新优化")
                try:
                    result = calibrate(lanes, reset=body["action"] == "reset_tuning")
                except (ValueError, RuntimeError, OSError) as exc:
                    raise Problem("校准失败，请检查原生库版本、驱动和上下文长度") from exc
                return dict(default=tuple(result["selected"]) == DEFAULT, seconds=result.get("seconds"))
        if body == {"action": "scan"}:
            with self.lock:
                return self.scan()
        if set(body) == {"batch"}:
            n = body["batch"]
            if type(n) is not int or not 1 <= n <= 8:
                raise Problem("无效的并行数量")
            with self.use():
                pool = server.pool
                if pool._elastic and self.selection["parallel"] == 0:
                    if n > 1 and pool.state()["residency"]["phase"] == "suspended":
                        with pool.reserve(wait_s=10):
                            pass
                    limit = 8 if pool.placement.slots == 256 else 2
                    pool.resize(min(n, limit))
                return pool.state()
        if (set(body) != set(self.selection) or not isinstance(body.get("model"), str)
                or body["model"] not in self.models or body["device"] not in ("cpu", "cuda")
                or any(type(body[k]) is not int for k in ("parallel", "vram", "positions"))
                or body["parallel"] not in (0, 1, 2, 4, 8)
                or not 0 <= body["vram"] <= 131072 or not 1 <= body["positions"] <= 12288
                or body["device"] == "cpu" and (body["parallel"] != 1 or body["vram"])):
            raise Problem("无效的推理设置")
        with self.use(change=True):
            if server.pool is not pool or pool.voices():
                raise Busy("请检查引擎状态或已注册的 API 音色")
            if body != self.selection:
                self._switch(server, body)
                from ._portable import remember
                remember(self.models[body["model"]])
            return self.info(server.pool)

    def _switch(self, server, body):
        cuda = body["device"] == "cuda"
        old = self.args.copy()
        if old["device"] == "cuda":
            old["idle_s"] = server.pool.state()["residency"]["idle_s"]
        args = dict(old, model=self.models[body["model"]], device=body["device"],
                    positions=body["positions"], sessions=body["parallel"] or 1,
                    compact_tower=cuda, vram_mib=body["vram"])
        if cuda:
            args["elastic"] = body["parallel"] == 0
        else:
            args.pop("elastic", None)
            args["idle_s"] = None
        server.warmup = dict(phase="warming", mode="settings")

        mode = "off"

        def install(config):
            nonlocal mode
            with ExitStack() as staging:
                new = staging.enter_context(self.open_pool(config.copy()))
                mode = self.prepare(new) if config["device"] == "cuda" else "off"
                self.stack.enter_context(staging.pop_all())
                server.pool = new
                server.idle_control = config["device"] == "cuda"
                self.args = config

        try:
            self.stack.close()
            install(args)
            self.selection = body.copy()
        except (ValueError, RuntimeError, OSError, MemoryError) as exc:
            try:
                install(old)
            except (ValueError, RuntimeError, OSError, MemoryError):
                # A GPU claimed by another application must not strand the UI.
                install(self.cpu_fallback())
                raise Problem("显卡不可用，已切换到 CPU") from exc
            raise Problem("加载失败，已恢复原配置。请检查模型是否兼容 Drama 3，或降低并行数和上下文长度") from exc
        finally:
            phase = "failed" if server.pool.state()["closed"] else "skipped" if mode == "off" else "ready"
            server.warmup = dict(phase=phase, mode=mode)
