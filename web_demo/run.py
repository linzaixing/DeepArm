"""
Launcher for the rs-00 web demo.
rs-00 网页 demo 启动脚本

Usage:
    python -m web_demo.run            # from project root
    python web_demo/run.py            # direct

Then open http://localhost:8000 in a browser.
"""

import uvicorn


def main() -> None:
    uvicorn.run(
        "web_demo.app:app",
        host="127.0.0.1",
        port=8000,
        reload=False,
        proxy_headers=False,
        log_level="info",
    )


if __name__ == "__main__":
    main()
