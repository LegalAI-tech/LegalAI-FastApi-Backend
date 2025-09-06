import logging
import sys

handler = logging.StreamHandler(sys.stdout)

formatter = logging.Formatter(
    "%(asctime)s - %(name)s - [%(levelname)s] - %(message)s"
)
handler.setFormatter(formatter)

logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)
logger.addHandler(handler)
logger.propagate = False 