"""客观评价体系。

公开 API::

    from musicgen.metrics import summarize, compare, to_markdown
    ref = summarize(test_pieces, "reference")
    gen = summarize(generated_pieces, "model")
    rows = compare(gen, ref, bootstrap=1000)
    print(to_markdown(rows))

无参考指标（``compute_metrics``）刻画单曲自身的统计特征；
集合级指标（``distribution_comparison``）衡量生成分布与参考分布的差距。
"""

from .core import (  # noqa: F401
    METRIC_SPECS,
    MetricSpec,
    PieceFeatures,
    compute_metrics,
    estimate_key,
    js_divergence,
    pitch_class_histogram,
    pitch_class_js_divergence,
)
from .report import (  # noqa: F401
    ALERTS,
    SetReport,
    check_alerts,
    compare,
    distribution_comparison,
    summarize,
    to_markdown,
)

__all__ = [
    "METRIC_SPECS",
    "MetricSpec",
    "PieceFeatures",
    "compute_metrics",
    "estimate_key",
    "js_divergence",
    "pitch_class_histogram",
    "pitch_class_js_divergence",
    "SetReport",
    "summarize",
    "compare",
    "distribution_comparison",
    "to_markdown",
    "check_alerts",
    "ALERTS",
]
