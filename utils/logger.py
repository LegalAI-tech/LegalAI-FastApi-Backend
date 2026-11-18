import logging
import sys

from utils.request_context import get_request_id


class RequestIdFilter(logging.Filter):
    """Stamps each log record with the ID of the request being handled ("-" outside one)."""

    def filter(self, record: logging.LogRecord) -> bool:
        record.request_id = get_request_id()
        return True


handler = logging.StreamHandler(sys.stdout)
handler.addFilter(RequestIdFilter())

formatter = logging.Formatter(
    "%(asctime)s - %(name)s - [%(levelname)s] - [%(request_id)s] - %(message)s"
)
handler.setFormatter(formatter)

logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)
logger.addHandler(handler)
logger.propagate = False
