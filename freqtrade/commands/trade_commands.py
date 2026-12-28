import logging
import signal
from typing import Any


logger = logging.getLogger(__name__)


def start_trading(args: dict[str, Any]) -> int:
    """Main entry point for trading mode"""
    # Import here to avoid loading worker module when it's not used
    from freqtrade.util.delay_sigterm import delay_sigterm
    from freqtrade.worker import Worker

    # Create and run worker
    worker = None
    try:
        signal.signal(signal.SIGTERM, delay_sigterm.handler)
        worker = Worker(args)
        worker.run()
    finally:
        if worker:
            logger.info("worker found ... calling exit")
            worker.exit()
    return 0
