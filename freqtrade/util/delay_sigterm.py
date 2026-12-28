import logging
import signal


logger = logging.getLogger(__name__)


class _DelaySigterm:
    """
    Context manager to delay a SIGTERM until an order is saved to the database.
    Otherwise, the order may exist on the exchange without the bot knowing about it.
    """

    def __init__(self) -> None:
        self._active = False
        self._pending = False

    def handler(self, signum, frame) -> None:
        """Signal handler for SIGTERM"""
        # Set before checking _active - orders can also be placed from other threads (RPC).
        self._pending = True
        if self._active:
            logger.info("SIGTERM received, stopping once the current order is saved.")
            return
        self._pending = False
        # Raise KeyboardInterrupt - so we can handle it in the same way as Ctrl-C
        raise KeyboardInterrupt()

    def __enter__(self) -> None:
        self._active = True

    def __exit__(self, *_) -> None:
        self._active = False
        if self._pending:
            self._pending = False
            # Signal handlers always run in the main thread
            signal.raise_signal(signal.SIGTERM)


delay_sigterm = _DelaySigterm()
