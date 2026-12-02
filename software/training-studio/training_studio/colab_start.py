"""Prepare and launch the upstream Training Studio inside a Colab runtime."""
import ctypes.util
import fcntl
import hashlib
import json
import http.client
import os
import platform
import shutil
import subprocess
import sys
import time
import tomllib
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from urllib.request import Request, urlopen

REVISION = "6354665bc7fe739e9f3ba436ea563047234231db"
REPOSITORY = "https://github.com/fanhao375/microduck-replica.git"
PORT = 8093


def studio_running():
    connection = http.client.HTTPConnection("127.0.0.1", PORT, timeout=3)
    try:
        connection.request("HEAD", "/")
        response = connection.getresponse()
        return response.status == 200 and response.getheader("Server", "").startswith("MicroduckTrainingStudio/")
    except ConnectionRefusedError:
        return False
    finally:
        connection.close()


def _fetch_range(url, target, first, last):
    request = Request(url, headers={"Range": f"bytes={first}-{last}"})
    for attempt in range(2):
        try:
            with urlopen(request, timeout=100) as response:
                length = last - first + 1
                if response.status != 206 or not response.headers.get("Content-Range", "").startswith(f"bytes {first}-{last}/"):
                    raise OSError("PyPI did not serve the requested range")
                data = response.read(length + 1)
                if len(data) != length:
                    raise OSError("Incomplete PyPI wheel range")
            with target.open("r+b", buffering=0) as stream:
                stream.seek(first)
                stream.write(data)
            return
        except OSError:
            if attempt:
                raise


def _wheel_matches(path, expected):
    if not path.is_file():
        return False
    with path.open("rb") as stream:
        return "sha256:" + hashlib.file_digest(stream, "sha256").hexdigest() == expected


def seed_large_wheels(engine, python, wheelhouse):
    """Speed up cold downloads of large PyPI artifacts, preserving uv.lock hashes."""
    if platform.machine() != "x86_64":
        return
    metadata = ("import json, importlib.metadata as m;"
                "print(json.dumps({d.metadata['Name'].lower().replace('_','-'):d.version for d in m.distributions()}))")
    installed = json.loads(subprocess.check_output([str(python), "-c", metadata], text=True))
    packages = tomllib.loads((engine / "uv.lock").read_text(encoding="utf-8"))["package"]
    wheelhouse.mkdir(exist_ok=True)
    requirements = []
    pending = []
    with ThreadPoolExecutor(max_workers=20) as pool:
        downloads = []
        for package in packages:
            name, version = package["name"], package["version"]
            if installed.get(name) == version:
                continue
            for wheel in package.get("wheels", []):
                url = wheel["url"]
                filename = url.rsplit("/", 1)[-1]
                if (wheel.get("size", 0) < 256 * 1024**2 or not url.startswith("https://files.pythonhosted.org/")
                        or "manylinux" not in filename or "x86_64" not in filename
                        or not any(tag in filename for tag in ("-cp312-cp312-", "-py3-none-"))):
                    continue
                requirements.append(f"{name}=={version} --hash={wheel['hash']}")
                path = wheelhouse / filename
                if _wheel_matches(path, wheel["hash"]):
                    continue
                partial = path.with_suffix(".partial")
                size, chunk = wheel["size"], 24 * 1024**2
                with partial.open("wb") as stream:
                    stream.truncate(size)
                pending.append((partial, path, wheel["hash"]))
                for start in range(0, size, chunk):
                    downloads.append(pool.submit(_fetch_range, url, partial, start, min(start + chunk, size) - 1))
        for index, result in enumerate(as_completed(downloads), 1):
            result.result()
            if index % 16 == 0 or index == len(downloads):
                print(f"正在下载大型 CUDA 依赖：{index}/{len(downloads)}", flush=True)
    for partial, path, expected in pending:
        if not _wheel_matches(partial, expected):
            raise OSError(f"PyPI wheel hash mismatch: {path.name}")
        partial.replace(path)
    if requirements:
        manifest = wheelhouse / "locked-requirements.txt"
        manifest.write_text(chr(10).join(requirements) + chr(10), encoding="utf-8")
        subprocess.run([sys.executable, "-m", "pip", "--python", str(python), "install",
                        "--quiet", "--no-index", "--no-deps", "--require-hashes",
                        "--find-links", str(wheelhouse), "-r", str(manifest)], check=True)


def prepare(work):
    if studio_running():
        print("现有 Colab 训练服务已启动。", flush=True)
        return
    gpu = subprocess.check_output(["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv"], text=True)
    print(gpu.strip(), flush=True)
    checkout = work / "source"
    checkout.mkdir(parents=True, exist_ok=True)
    if not (checkout / ".git").exists():
        subprocess.run(["git", "init", "--quiet"], cwd=checkout, check=True)
    head = subprocess.run(["git", "rev-parse", "--verify", "HEAD"], cwd=checkout, capture_output=True, text=True)
    if head.stdout.strip() != REVISION:
        subprocess.run(["git", "fetch", "--depth=1", REPOSITORY, REVISION], cwd=checkout, check=True)
        subprocess.run(["git", "checkout", "--detach", REVISION], cwd=checkout, check=True)
    uv = shutil.which("uv")
    if uv is None:
        tools = work / "tools"
        subprocess.run([sys.executable, "-m", "pip", "install", "--quiet", "--target", str(tools), "uv"], check=True)
        uv = str(tools / "bin" / "uv")
    env = os.environ.copy()
    env["PATH"] = os.pathsep.join((str(Path(uv).parent), env["PATH"]))
    env["MUJOCO_GL"] = "egl"
    if not ctypes.util.find_library("EGL"):
        subprocess.run(["apt-get", "update", "-qq"], check=True)
        subprocess.run(["apt-get", "install", "-y", "-qq", "libegl1"], check=True)
    engine = checkout / "software" / "training"
    studio = checkout / "software" / "training-studio"
    python = engine / ".venv/bin/python"
    if not python.is_file():
        subprocess.run([uv, "venv", "--python", "3.12"], cwd=engine, check=True)
    print("正在安装锁定的训练依赖。", flush=True)
    try:
        seed_large_wheels(engine, python, work / "verified-wheels")
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        print(f"大型包预下载不可用，继续使用 uv 安装：{error}", flush=True)
    command = [uv, "sync", "--frozen", "--python", "3.12"]
    with subprocess.Popen(command, cwd=engine, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          text=True, errors="replace") as process:
        for line in process.stdout:
            print(line.rstrip(), flush=True)
        if process.wait():
            raise subprocess.CalledProcessError(process.returncode, command)
    if studio_running():
        return
    probe = [str(python), "-c", "from mujoco import GLContext; ctx=GLContext(64,64); ctx.make_current(); ctx.free()"]
    egl = subprocess.run(probe, env=env, capture_output=True, text=True, timeout=30)
    if egl.returncode:
        print("Colab 的 EGL 无法初始化，评估视频改用 OSMesa 渲染。", flush=True)
        if not ctypes.util.find_library("OSMesa"):
            subprocess.run(["apt-get", "update", "-qq"], check=True)
            subprocess.run(["apt-get", "install", "-y", "-qq", "libosmesa6"], check=True)
        env["MUJOCO_GL"] = "osmesa"
        subprocess.run(probe, env=env, check=True, timeout=30)
    logfile = work / "studio.log"
    with logfile.open("a", encoding="utf-8") as log:
        server = subprocess.Popen(
            [str(python), str(studio / "run.py"), "--state-dir", str(work / "state")],
            cwd=studio, env=env, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    deadline = time.monotonic() + 90
    while server.poll() is None and time.monotonic() < deadline:
        if studio_running():
            print("Colab 训练服务已启动。", flush=True)
            return
        time.sleep(2)
    raise RuntimeError("Colab 训练服务未启动。\n" + logfile.read_text(encoding="utf-8")[-3000:])


def main():
    work = Path("/content/microduck-studio")
    work.mkdir(exist_ok=True)
    with (work / "setup.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        prepare(work)


if __name__ == "__main__":
    main()
