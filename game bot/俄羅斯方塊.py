
import base64
import hashlib
import json
import os
import secrets
import shutil
import socket
import struct
import subprocess
import sys
import tempfile
import time
import urllib.request
import winreg
from pathlib import Path
from urllib.parse import urlsplit




if sys.platform != "win32":
    raise SystemExit("此程式使用 Windows 內建瀏覽器介面，只支援 Windows。")




GAME_URL = "https://play.tetris.com/"
AI_READY_EXPRESSION = r"""(() => {
  const frame = document.getElementById("tetris-game-iframe");
  const gameWindow = frame && frame.contentWindow;
  const app = gameWindow && gameWindow.mBPSApp;
  if (!app || typeof app.setIsAIAutoModeOn !== "function") return null;
  const canvas = gameWindow.document.querySelector("#GameCanvas");
  const director = gameWindow.cc && gameWindow.cc.director;
  const scene = director && director.getScene();
  const canvasNode = scene && scene.children
    && scene.children.find((node) => node.name === "Canvas");
  const menuReady = Boolean(
    canvasNode && canvasNode.children
    && canvasNode.children.some((node) => node.name === "mainMenu-rootView")
  );
  if (!canvas || !menuReady) {
    return { enabled: app.getIsAIAutoModeOn(), canvasFound: Boolean(canvas), menuReady };
  }
  app.setIsAIAutoModeOn(true);
  frame.focus();
  gameWindow.focus();
  if (typeof gameWindow.takeKeyboardFocus === "function") {
    gameWindow.takeKeyboardFocus();
  } else {
    canvas.focus();
  }
  return {
    enabled: app.getIsAIAutoModeOn(),
    canvasFound: Boolean(canvas),
    menuReady,
  };
})()"""
GAME_STARTED_EXPRESSION = r"""(() => {
  const frame = document.getElementById("tetris-game-iframe");
  const gameWindow = frame && frame.contentWindow;
  const scene = gameWindow && gameWindow.cc && gameWindow.cc.director
    && gameWindow.cc.director.getScene();
  const canvasNode = scene && scene.children
    && scene.children.find((node) => node.name === "Canvas");
  return Boolean(
    canvasNode && canvasNode.children
    && canvasNode.children.some((node) => node.name === "game-rootView")
  );
})()"""




def find_browser():
    """尋找已安裝的 Chrome 或 Edge，不使用預設瀏覽器註冊流程。"""
    app_paths = (
        (winreg.HKEY_CURRENT_USER, r"Software\Microsoft\Windows\CurrentVersion\App Paths\chrome.exe"),
        (winreg.HKEY_LOCAL_MACHINE, r"Software\Microsoft\Windows\CurrentVersion\App Paths\chrome.exe"),
        (winreg.HKEY_CURRENT_USER, r"Software\Microsoft\Windows\CurrentVersion\App Paths\msedge.exe"),
        (winreg.HKEY_LOCAL_MACHINE, r"Software\Microsoft\Windows\CurrentVersion\App Paths\msedge.exe"),
        (winreg.HKEY_LOCAL_MACHINE, r"Software\WOW6432Node\Microsoft\Windows\CurrentVersion\App Paths\chrome.exe"),
        (winreg.HKEY_LOCAL_MACHINE, r"Software\WOW6432Node\Microsoft\Windows\CurrentVersion\App Paths\msedge.exe"),
    )
    for hive, key_path in app_paths:
        try:
            with winreg.OpenKey(hive, key_path) as key:
                executable, _ = winreg.QueryValueEx(key, None)
            if os.path.isfile(executable):
                return executable
        except OSError:
            pass


    roots = (
        os.environ.get("PROGRAMFILES"),
        os.environ.get("PROGRAMFILES(X86)"),
        os.environ.get("LOCALAPPDATA"),
    )
    relative_paths = (
        Path("Google/Chrome/Application/chrome.exe"),
        Path("Microsoft/Edge/Application/msedge.exe"),
    )
    for root in roots:
        if root:
            for relative_path in relative_paths:
                candidate = Path(root) / relative_path
                if candidate.is_file():
                    return str(candidate)
    raise RuntimeError("找不到 Chrome 或 Edge，請先安裝其中一個瀏覽器。")




def launch_browser():
    """以臨時瀏覽器設定啟動遊戲和本機 Chrome DevTools Protocol。"""
    executable = find_browser()
    profile = Path(tempfile.mkdtemp(prefix="tetris-ai-"))
    command = [
        executable,
        "--remote-debugging-port=0",
        "--remote-allow-origins=*",
        f"--user-data-dir={profile}",
        "--no-first-run",
        "--no-default-browser-check",
        "--new-window",
        GAME_URL,
    ]
    process = subprocess.Popen(command, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    port_file = profile / "DevToolsActivePort"
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline:
        if process.poll() is not None and not port_file.exists():
            shutil.rmtree(profile, ignore_errors=True)
            raise RuntimeError("瀏覽器無法啟動。")
        if port_file.exists():
            lines = port_file.read_text(encoding="utf-8").splitlines()
            if lines and lines[0].isdigit():
                return int(lines[0]), process, profile
        time.sleep(0.25)
    process.terminate()
    shutil.rmtree(profile, ignore_errors=True)
    raise RuntimeError("瀏覽器啟動逾時，沒有建立除錯連線。")




def get_json(url):
    """讀取本機瀏覽器提供的 JSON，不經過系統代理伺服器。"""
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(url, timeout=5) as response:
        return json.loads(response.read().decode("utf-8"))




def wait_for_game_target(port, timeout=60):
    deadline = time.monotonic() + timeout
    endpoint = f"http://127.0.0.1:{port}/json/list"
    while time.monotonic() < deadline:
        try:
            for target in get_json(endpoint):
                if target.get("type") == "page" and target.get("url", "").startswith(GAME_URL):
                    return target
        except (OSError, ValueError):
            pass
        time.sleep(0.5)
    raise RuntimeError("找不到 Tetris 分頁；請確認網路可連線至 play.tetris.com。")




class WebSocket:
    """供本檔使用的精簡 WebSocket，用來連接本機瀏覽器 DevTools。"""


    def __init__(self, url):
        parsed = urlsplit(url)
        if parsed.scheme != "ws" or not parsed.hostname or not parsed.port:
            raise RuntimeError("瀏覽器提供了無效的本機除錯連線。")


        self.socket = socket.create_connection((parsed.hostname, parsed.port), timeout=15)
        self.socket.settimeout(15)
        self.buffer = b""
        key = base64.b64encode(secrets.token_bytes(16)).decode("ascii")
        path = parsed.path or "/"
        if parsed.query:
            path += "?" + parsed.query
        host = f"{parsed.hostname}:{parsed.port}"
        request = (
            f"GET {path} HTTP/1.1\r\n"
            f"Host: {host}\r\n"
            "Upgrade: websocket\r\n"
            "Connection: Upgrade\r\n"
            f"Sec-WebSocket-Key: {key}\r\n"
            "Sec-WebSocket-Version: 13\r\n"
            "Origin: http://localhost\r\n\r\n"
        )
        self.socket.sendall(request.encode("ascii"))


        response = b""
        while b"\r\n\r\n" not in response:
            chunk = self.socket.recv(4096)
            if not chunk:
                raise RuntimeError("瀏覽器中斷了本機除錯連線。")
            response += chunk
        headers, self.buffer = response.split(b"\r\n\r\n", 1)
        if b" 101 " not in headers.split(b"\r\n", 1)[0]:
            raise RuntimeError("瀏覽器拒絕本機除錯連線。")


        expected = base64.b64encode(
            hashlib.sha1((key + "258EAFA5-E914-47DA-95CA-C5AB0DC85B11").encode("ascii")).digest()
        )
        if expected.lower() not in headers.lower():
            raise RuntimeError("瀏覽器除錯連線驗證失敗。")


    def _read_exactly(self, size):
        while len(self.buffer) < size:
            chunk = self.socket.recv(max(4096, size - len(self.buffer)))
            if not chunk:
                raise RuntimeError("瀏覽器已關閉除錯連線。")
            self.buffer += chunk
        result, self.buffer = self.buffer[:size], self.buffer[size:]
        return result


    def _send_frame(self, payload, opcode=1):
        mask = secrets.token_bytes(4)
        size = len(payload)
        if size < 126:
            header = bytes((0x80 | opcode, 0x80 | size))
        elif size < 65536:
            header = bytes((0x80 | opcode, 0x80 | 126)) + struct.pack("!H", size)
        else:
            header = bytes((0x80 | opcode, 0x80 | 127)) + struct.pack("!Q", size)
        masked = bytes(value ^ mask[index % 4] for index, value in enumerate(payload))
        self.socket.sendall(header + mask + masked)


    def send_json(self, value):
        self._send_frame(json.dumps(value, separators=(",", ":")).encode("utf-8"))


    def receive_json(self):
        fragments = bytearray()
        while True:
            first, second = self._read_exactly(2)
            opcode = first & 0x0F
            size = second & 0x7F
            if size == 126:
                size = struct.unpack("!H", self._read_exactly(2))[0]
            elif size == 127:
                size = struct.unpack("!Q", self._read_exactly(8))[0]
            mask = self._read_exactly(4) if second & 0x80 else None
            payload = self._read_exactly(size)
            if mask:
                payload = bytes(value ^ mask[index % 4] for index, value in enumerate(payload))


            if opcode == 8:
                raise RuntimeError("瀏覽器已關閉除錯連線。")
            if opcode == 9:
                self._send_frame(payload, opcode=10)
                continue
            if opcode in (1, 0):
                fragments.extend(payload)
                if first & 0x80:
                    return json.loads(fragments.decode("utf-8"))


    def close(self):
        try:
            self._send_frame(b"", opcode=8)
        except OSError:
            pass
        self.socket.close()




class DevTools:
    def __init__(self, websocket_url):
        self.websocket = WebSocket(websocket_url)
        self.next_id = 0


    def call(self, method, params=None):
        self.next_id += 1
        call_id = self.next_id
        self.websocket.send_json({"id": call_id, "method": method, "params": params or {}})
        while True:
            message = self.websocket.receive_json()
            if message.get("id") != call_id:
                continue
            if "error" in message:
                raise RuntimeError(message["error"].get("message", "瀏覽器指令失敗。"))
            return message.get("result", {})


    def evaluate(self, expression):
        result = self.call(
            "Runtime.evaluate",
            {"expression": expression, "returnByValue": True, "awaitPromise": True},
        )
        if "exceptionDetails" in result:
            detail = result["exceptionDetails"].get("text", "網頁指令執行失敗。")
            raise RuntimeError(detail)
        return result.get("result", {}).get("value")


    def press_enter(self):
        key = {
            "key": "Enter",
            "code": "Enter",
            "windowsVirtualKeyCode": 13,
            "nativeVirtualKeyCode": 13,
        }
        self.call("Input.dispatchKeyEvent", {**key, "type": "keyDown"})
        self.call("Input.dispatchKeyEvent", {**key, "type": "keyUp"})


    def close(self):
        self.websocket.close()




def main():
    print("正在啟動瀏覽器與 Tetris……", flush=True)
    port, browser_process, profile = launch_browser()
    devtools = None


    try:
        target = wait_for_game_target(port)
        devtools = DevTools(target["webSocketDebuggerUrl"])
        devtools.call("Page.enable")
        devtools.call("Runtime.enable")
        devtools.call("Page.bringToFront")


        print("正在等待遊戲初始化……", flush=True)
        deadline = time.monotonic() + 90
        status = None
        while time.monotonic() < deadline:
            status = devtools.evaluate(AI_READY_EXPRESSION)
            if (
                status
                and status.get("enabled")
                and status.get("canvasFound")
                and status.get("menuReady")
            ):
                break
            time.sleep(0.5)
        else:
            raise RuntimeError("遊戲主選單未完成載入，請確認 play.tetris.com 已正常顯示。")


        devtools.call("Page.bringToFront")
        print("已確認遊戲主選單與 AI 開關，正在開始遊戲……", flush=True)
        devtools.press_enter()
        start_deadline = time.monotonic() + 10
        while time.monotonic() < start_deadline:
            if devtools.evaluate(GAME_STARTED_EXPRESSION):
                break
            time.sleep(0.25)
        else:
            raise RuntimeError("AI 已啟用，但遊戲沒有進入盤面；請確認遊戲主選單是否已顯示。")


        print("AI 已啟用並送出開始鍵；遊戲正在瀏覽器中執行。", flush=True)
        print("停止時在這個終端機按 Ctrl+C，程式會關閉它啟動的瀏覽器。", flush=True)


        while True:
            time.sleep(2)
            devtools.call("Page.getLayoutMetrics")
    finally:
        if devtools is not None:
            try:
                devtools.call("Page.close")
            except Exception:
                pass
            devtools.close()
        if browser_process.poll() is None:
            browser_process.terminate()
        shutil.rmtree(profile, ignore_errors=True)




if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n已停止。")
    except Exception as error:
        print(f"啟動失敗：{error}")