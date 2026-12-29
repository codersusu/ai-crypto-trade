"""One image, two supervised Railway services."""

import asyncio
import os


def main():
    role = os.environ.get("PAPER_ROLE")
    if role == "worker":
        from .worker import main as worker

        asyncio.run(worker())
    elif role == "web":
        import uvicorn

        from .web import password

        password()
        if not os.getenv("DASHBOARD_DATABASE_URL") or any(
            os.getenv(k)
            for k in ("DATABASE_URL", "DB_READER_PASSWORD", "TELEGRAM_BOT_TOKEN", "RAILWAY_API_TOKEN")
        ):
            raise SystemExit("Web requires only the separate reader URL and dashboard credentials")
        uvicorn.run(
            "paper.web:app",
            host=os.getenv("HOST", "0.0.0.0"),
            port=int(os.getenv("PORT", "8080")),
            access_log=False,
            server_header=False,
            proxy_headers=False,
        )
    else:
        raise SystemExit("Set PAPER_ROLE to web or worker")


if __name__ == "__main__":
    main()
