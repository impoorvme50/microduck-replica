"""Connect the local Studio to its own Google Colab runtime."""
import http.client
import json
import re
import shlex
import shutil
import socket
import subprocess
import tempfile
import threading
import time
from contextlib import contextmanager
from pathlib import Path

from .config import StudioError

COLAB_STUDIO_PORT = 8093
SESSION = "microduck-studio"
ACCELERATORS = ("T4", "L4", "A100")


class _ForwardedHTTP(http.client.HTTPConnection):
    def __init__(self, socket_path):
        super().__init__("127.0.0.1", COLAB_STUDIO_PORT, timeout=80)
        self.socket_path = socket_path

    def connect(self):
        self.sock = socket.socket(socket.AF_UNIX)
        self.sock.settimeout(self.timeout)
        self.sock.connect(str(self.socket_path))


class ColabBridge:
    def __init__(self, state_dir):
        self.directory = Path(state_dir).resolve() / "colab"
        self.directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        self.lock = threading.RLock()
        self.mutations = threading.Lock()
        self.phase = "idle"
        self.detail = ""
        self.gpu = None
        self.selected = False
        self.endpoint = None
        self._closing = False
        self._tunnel = None
        self._temp = None

    def _base_command(self):
        colab = shutil.which("colab")
        if not colab and (candidate := Path.home() / ".local/bin/colab").is_file():
            colab = str(candidate)
        if not colab:
            raise RuntimeError("找不到 Google Colab CLI。请安装 google-colab-cli。")
        return [colab, "--config", str(self.directory / "sessions.json")]

    def _command(self, args, step, timeout, stdin=subprocess.DEVNULL):
        try:
            result = subprocess.run(args, stdin=stdin, capture_output=True, text=True, errors="replace", timeout=timeout)
        except subprocess.TimeoutExpired:
            raise RuntimeError(f"Colab {step} 超时。请检查网络后重新连接。") from None
        if result.returncode:
            lines = [line.strip() for line in (result.stdout + result.stderr).splitlines()
                     if line.strip() and "http" not in line and "token" not in line.lower()]
            hint = " 请在终端运行 colab usage 完成授权。" if step == "status" else ""
            raise RuntimeError(f"Colab {step} 失败。{hint} " + " ".join(lines[-4:])[-600:])
        return result.stdout

    def _cli(self, verb, *args, timeout=90):
        return self._command([*self._base_command(), verb, "-s", SESSION, *args], verb, timeout)

    def _get_endpoint(self):
        status = self._cli("status")
        match = re.search(r"^\[microduck-studio\]\s+([a-zA-Z0-9-]+)\s+\|", status, re.M)
        if match:
            return match[1]
        if "not found." in status:
            return None
        raise RuntimeError("无法确认 Colab 运行时状态，请检查 Colab CLI。")

    def status(self):
        with self.lock:
            if self.phase == "ready" and self._tunnel.poll() is not None:
                self._disconnected()
            return {"phase": self.phase, "detail": self.detail, "gpu": self.gpu,
                    "selected": self.selected, "accelerators": ACCELERATORS}

    def connect(self, accelerator):
        if accelerator not in ACCELERATORS:
            raise StudioError("请选择可用的 Colab GPU。")
        with self.lock:
            self.status()
            if self.phase not in ("connecting", "ready", "releasing"):
                self.phase, self.detail = "connecting", "正在查找工作台的 Colab 运行时。"
                threading.Thread(target=self._connect, args=(accelerator,), daemon=True).start()
            return self.status()

    def _connect(self, accelerator):
        try:
            self.endpoint = self._get_endpoint()
            if self.endpoint is None:
                self._cli("new", "--gpu", accelerator)
                self.endpoint = self._get_endpoint()
                if self.endpoint is None:
                    raise RuntimeError("Colab 未返回已创建的 GPU 运行时。")
            with self.lock:
                self.detail = "正在 Colab 检查 CUDA 并准备训练依赖。首次连接可能需要几分钟。"
            with self.lock:
                if self._closing:
                    return
                self._open_tunnel(accelerator)
                control = Path(self._temp.name) / "control.sock"
            self._wait_for_socket(control)
            with Path(__file__).with_name("colab_start.py").open(encoding="utf-8") as script:
                self._command(["ssh", "-F", "/dev/null", "-S", str(control), "-o", "ProxyCommand=false", "-T",
                               "root@colab-runtime", "python -u -"],
                              "启动训练服务", 1800, stdin=script)
            with self.forward("GET", "/api/state") as response:
                state = json.load(response)
                if response.status != 200 or state["mode"] != "real":
                    raise RuntimeError("Colab 训练服务返回异常状态。")
            environment = state["environment"]
            with self.lock:
                if self._closing:
                    return
                self.gpu = environment["gpu"]
                self.selected = True
                self.phase, self.detail = "ready", ("已连接 Colab GPU。" if environment["ready"]
                                                   else "Colab 已连接。请查看训练依赖检测结果。")
        except (OSError, RuntimeError, StudioError, subprocess.SubprocessError, http.client.HTTPException, ValueError, KeyError) as error:
            with self.lock:
                self._close_tunnel()
                self.phase, self.detail = "error", str(error)

    def _ssh_args(self, accelerator):
        identity = self.directory / "id_ed25519"
        if not identity.exists():
            subprocess.run(["ssh-keygen", "-q", "-t", "ed25519", "-N", "", "-f", str(identity)],
                           stdin=subprocess.DEVNULL, check=True, timeout=10)
        proxy = shlex.join([*self._base_command(), "ssh", "--proxy-mode", "-s", SESSION,
                            "--gpu", accelerator, "-i", str(identity)])
        return ["ssh", "-F", "/dev/null", "-i", str(identity),
                "-o", f"ProxyCommand={proxy}", "-o", f"HostKeyAlias={self.endpoint}",
                "-o", f'UserKnownHostsFile="{self.directory / "known_hosts"}"',
                "-o", "StrictHostKeyChecking=accept-new", "-o", "IdentitiesOnly=yes",
                "-o", "BatchMode=yes", "-o", "ServerAliveInterval=20", "-o", "ServerAliveCountMax=3"]

    def _open_tunnel(self, accelerator):
        self._close_tunnel()
        ssh = self._ssh_args(accelerator)
        self._temp = tempfile.TemporaryDirectory(prefix="md-colab-", dir="/tmp")
        channel = Path(self._temp.name) / "studio.sock"
        with (self.directory / "ssh.log").open("a", encoding="utf-8") as log:
            self._tunnel = subprocess.Popen(
                [*ssh, "-N", "-T", "-o", "ExitOnForwardFailure=yes",
                 "-M", "-S", str(Path(self._temp.name) / "control.sock"),
                 "-L", f"{channel}:127.0.0.1:{COLAB_STUDIO_PORT}", "root@colab-runtime"],
                stdin=subprocess.DEVNULL, stdout=log, stderr=log,
            )

    def _wait_for_socket(self, path):
        with self.lock:
            process = self._tunnel
        deadline = time.monotonic() + 25
        while process is not None and process.poll() is None and time.monotonic() < deadline:
            if path.exists():
                return
            time.sleep(0.2)
        log = self.directory / "ssh.log"
        detail = log.read_text(encoding="utf-8", errors="replace").splitlines()[-3:] if log.is_file() else []
        raise RuntimeError("Colab 转发未启动。 " + " ".join(line for line in detail if "http" not in line)[-450:])

    @contextmanager
    def forward(self, method, path, payload=None, byte_range=None):
        with self.lock:
            if method == "POST" and self.phase == "releasing":
                raise StudioError("正在释放 Colab 运行时。", 409)
            if self._temp is None:
                raise StudioError("Colab 连接已中断，请在计算环境重新连接。", 503)
            channel = Path(self._temp.name) / "studio.sock"
            process = self._tunnel
        connection = _ForwardedHTTP(channel)
        headers = {}
        if payload is not None:
            headers["Content-Type"] = "application/json"
        if byte_range:
            headers["Range"] = byte_range
        try:
            connection.request(method, path, None if payload is None else json.dumps(payload), headers)
            response = connection.getresponse()
        except (OSError, http.client.HTTPException):
            with self.lock:
                if self._tunnel is process and self.phase == "ready":
                    self._disconnected()
            connection.close()
            raise StudioError("无法连接 Colab 训练服务，请在计算环境重新连接。", 503) from None
        try:
            yield response
        finally:
            connection.close()

    def release(self):
        with self.mutations, self.lock:
            if self.phase in ("connecting", "releasing"):
                raise StudioError("Colab 正在处理连接，请稍候。", 409)
            if self.phase == "ready":
                with self.forward("GET", "/api/state") as response:
                    if json.load(response)["active_run_id"]:
                        raise StudioError("请先在工作台停止当前训练或等待操作结束。", 409)
            self.phase = "releasing"
            self.detail = "正在释放工作台的 Colab 运行时。"
            threading.Thread(target=self._release, daemon=True).start()
            return self.status()

    def _release(self):
        try:
            if self._get_endpoint() is not None:
                self._cli("stop")
            with self.lock:
                self._close_tunnel()
                self.selected, self.endpoint, self.gpu = False, None, None
                self.phase, self.detail = "idle", "Colab 运行时已释放。"
        except (OSError, RuntimeError) as error:
            with self.lock:
                self.phase, self.detail = "error", str(error)

    def _disconnected(self):
        self._close_tunnel()
        self.phase, self.detail = "error", "Colab 连接已中断。可重新连接现有运行时。"

    def _close_tunnel(self):
        if self._tunnel is not None:
            if self._tunnel.poll() is None:
                self._tunnel.terminate()
                try:
                    self._tunnel.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    self._tunnel.kill()
                    self._tunnel.wait()
            self._tunnel = None
        if self._temp is not None:
            self._temp.cleanup()
            self._temp = None

    def shutdown(self):
        with self.lock:
            self._closing = True
            self._close_tunnel()
