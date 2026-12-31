import gc
import logging
import platform


logger = logging.getLogger(__name__)


def gc_set_threshold(live: bool = False):
    """
    Reduce number of GC runs to improve performance (explanation video)
    https://www.youtube.com/watch?v=p4Sn6UcFTOU

    :param live: Long running process (trade mode). Only reduce young generation runs,
        as older generations which are almost never collected would never free
        reference cycles which survive a young collection.
    """
    if platform.python_implementation() == "CPython":
        if live:
            gc.set_threshold(50_000)
        else:
            gc.set_threshold(50_000, 500, 1000)
        logger.debug("Adjusting python allocations to reduce GC runs")
