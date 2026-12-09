"""沙盘启动入口：python3 run.py [--port 8000] [--data 目录]"""

from __future__ import annotations

import argparse

from web.app import create_app


def main() -> None:
    parser = argparse.ArgumentParser(description="线网训练沙盘")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--data", default=None, help="数据根目录，缺省为 ./sandbox_data")
    args = parser.parse_args()
    app = create_app(args.data)
    print(f"沙盘已启动：http://{args.host}:{args.port}")
    app.run(host=args.host, port=args.port, debug=False)


if __name__ == "__main__":
    main()
