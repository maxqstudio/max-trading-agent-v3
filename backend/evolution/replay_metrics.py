"""Closed reference-trade evidence; counterfactual profits never enter these totals."""


def empty_metrics():
    return dict(count=0, net=0., sum_r=0., risk_sum=0., risk_max=0., costs=0.)


def record_metrics(metrics, *, net, pnl_r, initial_risk, costs):
    metrics["count"] += 1
    metrics["net"] += net
    metrics["sum_r"] += pnl_r
    metrics["risk_sum"] += initial_risk
    metrics["risk_max"] = max(metrics["risk_max"], initial_risk)
    metrics["costs"] += costs


def report_metrics(metrics):
    n = metrics["count"]
    return dict(expectancy_r=metrics["sum_r"] / n if n else None,
        average_pnl_per_trade=metrics["net"] / n if n else None,
        initial_risk_exposure=dict(total=metrics["risk_sum"], average=metrics["risk_sum"] / n if n else None,
            maximum_individual=metrics["risk_max"], basis="initial risk of closed reference trades; not concurrent portfolio exposure"),
        transaction_costs=dict(total=metrics["costs"], average=metrics["costs"] / n if n else None,
            basis="estimated commission plus incurred spread/slippage on closed reference trades"),
        metric_basis="closed reference trades only")
