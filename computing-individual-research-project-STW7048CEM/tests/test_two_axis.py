"""Invariants of the two-axis decomposition (read-only).

These are the properties the thesis relies on when it reads demand_share as a
utilisation proxy.  If one of them does not hold, the proxy is not measuring
what it claims to measure.
"""

from __future__ import annotations

CENT = 0.01


# --------------------------------------------------------------------------
# cost conservation
# --------------------------------------------------------------------------

def test_axis_costs_reconcile_to_total_cost_per_resource(con):
    """alloc + demand + idle + other must equal cost for every resource, to the cent.

    ``other_cost`` carries tax, fees and any usage type the taxonomy does not yet
    place on an axis.  Including it makes the identity complete rather than
    approximate - without it the residual silently absorbs classification gaps.
    """
    offenders = con.execute(
        f"""SELECT resource_id, service,
                   round(cost, 4)                                   AS cost,
                   round(alloc_cost + demand_cost + idle_cost + other_cost, 4)   AS axes,
                   round(cost - (alloc_cost + demand_cost + idle_cost + other_cost), 4) AS residual
            FROM resource_profile
            WHERE abs(cost - (alloc_cost + demand_cost + idle_cost + other_cost)) > {CENT}
            ORDER BY abs(cost - (alloc_cost + demand_cost + idle_cost + other_cost)) DESC"""
    ).fetchall()
    total = con.execute(
        "SELECT round(sum(cost - (alloc_cost + demand_cost + idle_cost + other_cost)), 2) FROM resource_profile"
    ).fetchone()[0]
    assert offenders == [], (
        f"{len(offenders)} resources do not reconcile; unattributed total ${total}; "
        f"worst: {offenders[:5]}"
    )


def test_other_cost_column_matches_the_other_axis(con):
    """``other_cost`` must account for exactly the unclassified spend, no more.

    ``other_cost`` is the escape hatch for tax, fees and usage types the taxonomy
    has not placed on an axis.  If it drifts away from the 'other' axis total,
    either the taxonomy changed without the aggregation following it, or real
    allocation/demand spend is being dumped into the residual bucket -- which
    would quietly inflate the unclassified share and weaken the proxy.
    """
    # coalesce: an estate with nothing unclassified sums to NULL, not to zero
    profile_other = con.execute(
        "SELECT coalesce(round(sum(other_cost), 2), 0.0) FROM resource_profile"
    ).fetchone()[0]
    axis_other = con.execute(
        """SELECT round(sum(c.line_item_unblended_cost), 2)
           FROM cur c
           LEFT JOIN usage_type_axis a ON a.usage_type = c.line_item_usage_type
           WHERE (a.axis IS NULL OR a.axis = 'other')
             AND c.line_item_resource_id IS NOT NULL
             AND c.line_item_resource_id <> ''"""
    ).fetchone()[0] or 0.0
    assert abs(profile_other - axis_other) <= CENT, (
        f"other_cost totals ${profile_other} but the 'other' axis totals "
        f"${axis_other}; the aggregation and the taxonomy have diverged"
    )


def test_unclassified_share_stays_negligible(con):
    """The taxonomy must classify essentially all spend.

    The thesis reads allocation-versus-demand as a utilisation proxy.  That claim
    weakens in proportion to how much spend sits outside both axes, so the
    unclassified share is capped rather than merely reported.
    """
    unclassified, total = con.execute(
        """SELECT round(sum(CASE WHEN axis = 'other' THEN cost ELSE 0 END), 2),
                  round(sum(cost), 2)
           FROM usage_type_axis"""
    ).fetchone()
    share = unclassified / total
    assert share < 0.001, (
        f"unclassified spend is ${unclassified} of ${total} ({share:.3%}); "
        "extend ALLOCATION_UNITS/DEMAND_UNITS in src/features/two_axis.py"
    )


def test_axis_components_are_never_negative(con):
    assert con.execute(
        """SELECT count(*) FROM resource_profile
           WHERE alloc_cost < 0 OR demand_cost < 0 OR idle_cost < 0 OR cost < 0"""
    ).fetchone()[0] == 0


# --------------------------------------------------------------------------
# bounded features
# --------------------------------------------------------------------------

def test_duty_cycle_in_zero_exclusive_to_one_inclusive(con):
    offenders = con.execute(
        """SELECT resource_id, billed_hours, wall_hours, duty_cycle
           FROM resource_profile
           WHERE duty_cycle IS NULL OR duty_cycle <= 0 OR duty_cycle > 1
           LIMIT 10"""
    ).fetchall()
    assert offenders == [], f"duty_cycle outside (0, 1]: {offenders}"


def test_billed_hours_never_exceed_wall_hours(con):
    assert con.execute(
        "SELECT count(*) FROM resource_profile WHERE billed_hours > wall_hours"
    ).fetchone()[0] == 0


def test_flatness_in_zero_exclusive_to_one_inclusive(con):
    offenders = con.execute(
        """SELECT resource_id, mean_hourly_cost, sd_hourly_cost, cost_cv, flatness
           FROM resource_profile
           WHERE flatness <= 0 OR flatness > 1
           LIMIT 10"""
    ).fetchall()
    assert offenders == [], f"flatness outside (0, 1]: {offenders}"


def test_null_flatness_only_where_mean_hourly_cost_is_zero(con):
    """1/(1+CV) is NULL exactly when CV is undefined, i.e. mean cost is zero."""
    offenders = con.execute(
        """SELECT resource_id, mean_hourly_cost FROM resource_profile
           WHERE flatness IS NULL AND mean_hourly_cost <> 0 LIMIT 10"""
    ).fetchall()
    assert offenders == [], f"flatness NULL without a zero mean: {offenders}"


def test_demand_share_in_unit_interval_or_null(con):
    offenders = con.execute(
        """SELECT resource_id, alloc_cost, demand_cost, demand_share
           FROM resource_profile
           WHERE demand_share IS NOT NULL AND (demand_share < 0 OR demand_share > 1)
           LIMIT 10"""
    ).fetchall()
    assert offenders == [], f"demand_share outside [0, 1]: {offenders}"


def test_null_demand_share_only_where_both_axes_are_zero(con):
    offenders = con.execute(
        """SELECT resource_id, alloc_cost, demand_cost FROM resource_profile
           WHERE demand_share IS NULL AND (alloc_cost + demand_cost) <> 0 LIMIT 10"""
    ).fetchall()
    assert offenders == [], f"demand_share NULL with a non-zero denominator: {offenders}"


# --------------------------------------------------------------------------
# derived flags
# --------------------------------------------------------------------------

def test_pure_allocation_matches_its_definition(con):
    offenders = con.execute(
        """SELECT resource_id, alloc_cost, demand_cost, pure_allocation
           FROM resource_profile
           WHERE pure_allocation IS DISTINCT FROM (demand_cost = 0 AND alloc_cost > 0)
           LIMIT 10"""
    ).fetchall()
    assert offenders == [], f"pure_allocation disagrees with its definition: {offenders}"


def test_log_alloc_demand_defined_exactly_when_both_axes_positive(con):
    offenders = con.execute(
        """SELECT resource_id, alloc_cost, demand_cost, log_alloc_demand
           FROM resource_profile
           WHERE (log_alloc_demand IS NOT NULL)
              <> (demand_cost > 0 AND alloc_cost > 0)
           LIMIT 10"""
    ).fetchall()
    assert offenders == [], f"log_alloc_demand definedness is wrong: {offenders}"


# --------------------------------------------------------------------------
# lifecycle boundaries
# --------------------------------------------------------------------------

LIFECYCLE_BOUNDS = {
    "a_subhour": (None, 1),
    "b_day": (1, 24),
    "c_week": (24, 168),
    "d_month": (168, 720),
    "e_halfyear": (720, 4320),
    "f_persistent": (4320, None),
}

RECOMPUTED = """
CASE
    WHEN wall_hours <    1 THEN 'a_subhour'
    WHEN wall_hours <   24 THEN 'b_day'
    WHEN wall_hours <  168 THEN 'c_week'
    WHEN wall_hours <  720 THEN 'd_month'
    WHEN wall_hours < 4320 THEN 'e_halfyear'
    ELSE                        'f_persistent'
END
"""


def test_lifecycle_class_matches_wall_hours_row_by_row(con):
    offenders = con.execute(
        f"""SELECT resource_id, wall_hours, lifecycle_class, {RECOMPUTED} AS expected
            FROM resource_profile
            WHERE lifecycle_class IS DISTINCT FROM ({RECOMPUTED})
            LIMIT 10"""
    ).fetchall()
    assert offenders == [], f"lifecycle_class disagrees with wall_hours: {offenders}"


def test_each_lifecycle_class_stays_inside_its_half_open_interval(con):
    rows = con.execute(
        """SELECT lifecycle_class, min(wall_hours), max(wall_hours), count(*)
           FROM resource_profile GROUP BY 1 ORDER BY 1"""
    ).fetchall()
    assert rows, "resource_profile is empty"
    for cls, lo, hi, _n in rows:
        assert cls in LIFECYCLE_BOUNDS, f"unknown lifecycle_class {cls!r}"
        lower, upper = LIFECYCLE_BOUNDS[cls]
        if lower is not None:
            assert lo >= lower, f"{cls}: min wall_hours {lo} below boundary {lower}"
        if upper is not None:
            assert hi < upper, f"{cls}: max wall_hours {hi} at or above boundary {upper}"


def test_boundary_values_land_on_the_upper_class(con):
    """Exactly-at-the-edge wall_hours belong to the class above, where present.

    The CASE is half-open (``< boundary``), so wall_hours == boundary must fall
    into the next class up.  Classes with no resource at the exact edge are
    skipped rather than asserted into existence.
    """
    checked = 0
    for boundary, expected in ((1, "b_day"), (24, "c_week"), (168, "d_month"),
                               (720, "e_halfyear"), (4320, "f_persistent")):
        classes = con.execute(
            "SELECT DISTINCT lifecycle_class FROM resource_profile WHERE wall_hours = ?",
            [boundary],
        ).fetchall()
        if not classes:
            continue
        checked += 1
        assert classes == [(expected,)], (
            f"wall_hours == {boundary} should be {expected}, got {classes}"
        )
    assert checked > 0, "no resource sits on any lifecycle boundary"
