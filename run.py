import sys
import os
import subprocess
import time
import argparse

# Force UTF-8 output encoding for Windows consoles
if hasattr(sys.stdout, 'reconfigure'):
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except Exception:
        pass


def start_backend(port=8000):
    print(f"[*] Starting FastAPI Backend on port {port}...")
    cmd = [sys.executable, "-m", "uvicorn", "backend.main:app", "--host", "0.0.0.0", "--port", str(port), "--reload"]
    return subprocess.Popen(cmd)


def start_frontend(port=8501):
    print(f"[*] Starting Streamlit Frontend on port {port}...")
    cmd = [sys.executable, "-m", "streamlit", "run", "frontend/app.py", "--server.port", str(port), "--server.headless", "true"]
    return subprocess.Popen(cmd)


def main():
    parser = argparse.ArgumentParser(description="EcoSmart AI Waste Management Platform Launcher")
    parser.add_argument("--mode", choices=["all", "backend", "frontend"], default="all", help="Execution mode")
    parser.add_argument("--api-port", type=int, default=8000, help="FastAPI port")
    parser.add_argument("--ui-port", type=int, default=8501, help="Streamlit port")
    args = parser.parse_args()

    processes = []

    try:
        if args.mode in ["all", "backend"]:
            p_backend = start_backend(args.api_port)
            processes.append(p_backend)
            time.sleep(2)

        if args.mode in ["all", "frontend"]:
            p_frontend = start_frontend(args.ui_port)
            processes.append(p_frontend)

        print("\n" + "="*60)
        print("  EcoSmart AI Waste Management System is Running!")
        if args.mode in ["all", "frontend"]:
            print(f"  [UI]  Streamlit Dashboard : http://localhost:{args.ui_port}")
        if args.mode in ["all", "backend"]:
            print(f"  [API] FastAPI Swagger API : http://localhost:{args.api_port}/docs")
        print("="*60 + "\n")
        print("Press Ctrl+C to terminate all services...\n")

        for p in processes:
            p.wait()

    except KeyboardInterrupt:
        print("\n[*] Shutting down EcoSmart services...")
        for p in processes:
            p.terminate()
        sys.exit(0)


if __name__ == "__main__":
    main()
