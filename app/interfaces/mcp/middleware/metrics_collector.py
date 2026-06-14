import time
import logging
from collections import defaultdict
from typing import Dict, List

logger = logging.getLogger(__name__)


class MetricsCollector:
    def __init__(self):
        self._start_time = time.time()
        self.tool_calls: Dict[str, int] = defaultdict(int)
        self.tool_durations: Dict[str, List[float]] = defaultdict(list)
        self.tool_errors: Dict[str, int] = defaultdict(int)
        self.tool_mode_usage: Dict[str, Dict[str, int]] = defaultdict(lambda: defaultdict(int))

    def record_tool_call(self, tool_name: str, mode: str) -> None:
        self.tool_calls[tool_name] += 1
        self.tool_mode_usage[tool_name][mode] += 1

    def record_tool_duration(self, tool_name: str, duration: float) -> None:
        self.tool_durations[tool_name].append(duration)

    def record_tool_success(self, tool_name: str) -> None:
        pass

    def record_tool_error(self, tool_name: str, error: str) -> None:
        self.tool_errors[tool_name] += 1
        logger.warning("Tool error [%s]: %s", tool_name, error)

    def get_metrics(self) -> Dict:
        uptime = time.time() - self._start_time
        avg_durations = {
            name: sum(d) / len(d)
            for name, d in self.tool_durations.items()
            if d
        }
        return {
            "uptime_seconds": uptime,
            "tool_calls": dict(self.tool_calls),
            "tool_errors": dict(self.tool_errors),
            "avg_durations": avg_durations,
            "mode_usage": {k: dict(v) for k, v in self.tool_mode_usage.items()},
        }

    def print_summary(self) -> None:
        logger.info("Metrics: %s", self.get_metrics())
