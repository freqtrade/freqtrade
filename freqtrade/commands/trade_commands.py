import logging
import signal
from typing import Any


logger = logging.getLogger(__name__)


def start_trading(args: dict[str, Any]) -> int:
    """Main entry point for trading mode"""
    # Import here to avoid loading worker module when it's not used
    from freqtrade.worker import Worker

    worker: Worker | None = None

    def term_handler(signum, frame):
        if worker and worker.request_stop():
            return
        # Raise KeyboardInterrupt - so we can handle it in the same way as Ctrl-C
        raise KeyboardInterrupt()

    # Create and run worker
    try:
        signal.signal(signal.SIGTERM, term_handler)
        worker = Worker(args)
        worker.run()
    finally:
        if worker:
            logger.info("worker found ... calling exit")
            worker.exit()
    return 0
