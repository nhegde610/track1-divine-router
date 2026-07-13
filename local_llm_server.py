import subprocess
import time
import urllib.request
import urllib.error
import atexit
import sys
import os
import logging
import threading
import config
import prompts_config

log = logging.getLogger("router.local_llm_server")

_process = None
_restart_thread = None
_restart_errors = []

def _cleanup():
    global _process
    if _process is not None:
        log.info("Terminating llama-server background process (PID %d)...", _process.pid)
        _process.terminate()
        try:
            _process.wait(timeout=5)
            log.info("llama-server background process terminated successfully.")
        except subprocess.TimeoutExpired:
            log.warning("llama-server did not terminate in 5 seconds. Killing it...")
            _process.kill()
            _process.wait()
        _process = None

def start_server(timeout=90):
    """
    Launch llama-server and block until it becomes healthy.
    Crashes the application (raises Exception) if start or load fails.
    """
    global _process
    
    # Check if model weight file exists before starting
    if not os.path.exists(config.LOCAL_MODEL_PATH):
        msg = f"Local model weights file not found at: {config.LOCAL_MODEL_PATH}. Cannot start llama.cpp server."
        log.critical(msg)
        raise FileNotFoundError(msg)
        
    cmd = ["./llama-server"]
    for flag, val in prompts_config.LLAMA_SERVER_FLAGS.items():
        cmd.append(flag)
        if val is not None:
            cmd.append(str(val))
    
    log.info("Starting llama-server command: %s", " ".join(cmd))
    try:
        _process = subprocess.Popen(
            cmd,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL
        )
        log.info("llama-server subprocess spawned (PID %d).", _process.pid)
        atexit.register(_cleanup)
    except Exception as e:
        log.critical("Failed to launch llama-server process: %s", e)
        raise RuntimeError(f"Could not spawn llama-server: {e}")
        
    # Poll health endpoint
    health_url = "http://127.0.0.1:8080/health"
    start_time = time.monotonic()
    log.info("Waiting for llama-server to become healthy (timeout=%ds)...", timeout)
    
    while True:
        # Check if the process exited prematurely
        exit_code = _process.poll()
        if exit_code is not None:
            msg = f"llama-server exited unexpectedly with code {exit_code} during startup."
            log.critical(msg)
            raise RuntimeError(msg)
            
        try:
            # Probe health
            with urllib.request.urlopen(health_url, timeout=2) as resp:
                if resp.status == 200:
                    log.info("llama-server is healthy and ready to serve! (time taken: %.1fs)", time.monotonic() - start_time)
                    return True
        except (urllib.error.URLError, TimeoutError, OSError):
            # Not ready yet, keep polling
            pass
            
        if time.monotonic() - start_time > timeout:
            msg = f"llama-server startup timed out after {timeout} seconds."
            log.critical(msg)
            _cleanup()
            raise TimeoutError(msg)
            
        time.sleep(2)


def _restart_server_thread():
    try:
        log.info("Background thread: Cleaning up dead server...")
        _cleanup()
        log.info("Background thread: Attempting to start llama-server...")
        start_server(timeout=90)
        import main
        main.local_server_running = True
        log.info("Background thread: llama-server successfully restarted and online.")
    except Exception as e:
        log.error("Background thread: Failed to restart llama-server: %s", e)
        _restart_errors.append(e)


def trigger_background_restart():
    global _restart_thread
    if _restart_thread is not None and _restart_thread.is_alive():
        log.info("Background restart is already in progress.")
        return
    _restart_thread = threading.Thread(target=_restart_server_thread, daemon=True)
    _restart_thread.start()
    log.info("Triggered background restart thread.")


def is_server_healthy() -> bool:
    """
    Checks if the local llama-server health endpoint returns 200.
    """
    health_url = "http://127.0.0.1:8080/health"
    try:
        with urllib.request.urlopen(health_url, timeout=2) as resp:
            if resp.status == 200:
                return True
    except Exception:
        pass
    return False
