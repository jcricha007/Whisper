"""Numerical accuracy and file compatibility of the CFD result viewer."""

import csv
import math

import pytest

from whisper.workbench.cfd_results import (COMPUTED_EFFICIENCY, SAMPLE_AXIS, describe_column,
                               export_summary, plot_sample_indices, read_result_table, summarize)
from whisper.workbench.cfd_view import scan_case_results


EXAMPLE = """Time_Iter,Outer_Iter,Inner_Iter,rms[Rho],rms[RhoU],rms[RhoV],rms[RhoE],rms[k],rms[w],RefForce,CD,CL,CSF,CMx,CMy,CMz,CFx,CFy,CFz,CEff,Buffet
0,0,0.0,-4.699065778,-17.06939277,-17.43060744,-4.248816521,-8.749703724,-2.418611016,0.32,0.1031414198,0.05485764363,0,0,0,0.0498942461,0.1031414198,0.05485764363,0,0.5318682226,0.002691596704
0,0,1.0,-4.81960966,-5.195277425,-4.922669689,-4.366933113,-8.762295008,0.1388914794,0.32,0.1412940681,0.07214493504,0,0,0,0.065845962,0.1412940681,0.07214493504,0,0.5106013012,0.002691596704
"""


def read(tmp_path, text=EXAMPLE, name="history.csv"):
    path = tmp_path / name
    path.write_text(text, encoding="utf-8")
    return read_result_table(path)


def test_user_history_coefficients_and_log_residuals_are_not_rescaled(tmp_path):
    table = read(tmp_path)
    assert len(table.rows) == 2 and len(table.headers) == 21
    assert table.numeric["CL"][-1] == pytest.approx(.07214493504)
    assert table.numeric["rms[w]"][-1] == pytest.approx(.1388914794)
    assert table.numeric["RefForce"][-1] == .32
    assert table.numeric[COMPUTED_EFFICIENCY][-1] == pytest.approx(.07214493504 / .1412940681)
    assert not table.transient
    assert table.default_axis(table.indices()) == "Inner_Iter"
    assert table.groups()["Residuals"] == list(table.headers[3:9])
    assert not table.warnings


def test_bom_padded_quoted_su2_headers_and_fortran_exponents(tmp_path):
    table = read(tmp_path, '\ufeff"Inner_Iter" , "CL" , "CD"\n0, 2.5D-1, 1.0d-2\n')
    assert table.headers == ("Inner_Iter", "CL", "CD")
    assert table.numeric["CL"] == (.25,)
    assert table.numeric[COMPUTED_EFFICIENCY] == (25.,)


@pytest.mark.parametrize("separator,name", [("\t", "table.tsv"), (";", "table.csv")])
def test_generic_tables_preserve_text_and_support_numeric_plots(tmp_path, separator, name):
    table = read(tmp_path, separator.join(("Case", "Mach", "Pressure")) + "\n" +
                 separator.join(("test", ".8", "101325")), name)
    assert table.rows == (("test", ".8", "101325"),)
    assert table.numeric == {"Mach": (.8,), "Pressure": (101325.,)}
    assert table.default_axis(table.indices()) == SAMPLE_AXIS


def test_malformed_rows_repeated_headers_and_nonfinite_values_are_visible(tmp_path):
    table = read(tmp_path, "Iter,CL,CD\n0,.5,.01\nIter,CL,CD\n1,nan,0\n2,inf,.02\n3,,bad\n4,.6\n")
    assert len(table.rows) == 4
    assert len(table.warnings) == 3
    assert math.isnan(table.numeric["CL"][-1])
    assert math.isnan(table.numeric[COMPUTED_EFFICIENCY][1])
    assert math.isnan(summarize(table.numeric["CL"], table.indices(), 4).latest)
    assert summarize(table.numeric["CL"], table.indices(), 4).count == 1
    assert summarize(table.numeric["CL"], table.indices(), 4).mean == .5


@pytest.mark.parametrize("text", ["", "CL,CD\n", "CL,CL\n.1,.2\n", ",CD\n.1,.2\n", "A,B\nx,y\n"])
def test_invalid_tables_report_actionable_errors(tmp_path, text):
    with pytest.raises(ValueError):
        read(tmp_path, text)


def test_transient_endpoints_keep_final_inner_iteration_per_physical_step(tmp_path):
    table = read(tmp_path, "Time_Iter,Inner_Iter,Cur_Time,CL,CD\n"
                 "0,0,.001,.2,.02\n0,1,.001,.4,.01\n1,0,.002,.3,.02\n1,1,.002,.6,.01\n")
    assert table.transient
    assert table.indices(True) == [1, 3]
    assert table.default_axis(table.indices(True)) == "Cur_Time"
    assert summarize(table.numeric["CL"], table.indices(True), 2).mean == .5
    assert summarize(table.numeric["CL"], table.indices(False), 4).mean == .375


def test_restarts_preserve_file_order_and_never_sort_or_merge_old_steps(tmp_path):
    table = read(tmp_path, "Time_Iter,Inner_Iter,CL\n0,0,.1\n0,1,.2\n1,0,.3\n0,0,.4\n0,1,.5\n")
    assert table.indices(True) == [1, 2, 4]
    assert table.default_axis(table.indices(True)) == SAMPLE_AXIS
    steady = read(tmp_path, "Inner_Iter,CL\n0,.1\n1,.2\n0,.3\n", "restart.csv")
    assert steady.default_axis(steady.indices()) == SAMPLE_AXIS


def test_population_statistics_and_adjacent_window_drift():
    stats = summarize([1., 2., 3., 4.], [0, 1, 2, 3], 2)
    assert stats.latest == 4 and stats.count == 2
    assert stats.mean == 3.5 and stats.standard_deviation == .5
    assert stats.minimum == 3 and stats.maximum == 4 and stats.spread == 1
    assert stats.mean_change == 2
    assert math.isnan(summarize([1., 2., 3.], [0, 1, 2], 2).mean_change)
    assert math.isnan(summarize([math.nan], [0], 2).mean)
    assert math.isnan(summarize([], [], 2).latest)
    with pytest.raises(ValueError):
        summarize([1], [0], 0)


def test_summary_export_contains_exact_window_and_sampling(tmp_path):
    table = read(tmp_path)
    target = tmp_path / "statistics.csv"
    export_summary(table, target, table.indices(), 1)
    with target.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    lift = next(row for row in rows if row["Column"] == "CL")
    assert float(lift["Latest"]) == pytest.approx(.07214493504)
    assert lift["Window"] == "1" and lift["Sampling"] == "All written rows"
    assert table.path.read_text() == EXAMPLE


def test_named_tables_discovered_and_definitions_are_physical(tmp_path):
    read(tmp_path, name="table_coefficients.csv")
    assert scan_case_results(tmp_path)[0].path.name == "table_coefficients.csv"
    assert "logarithmic" in describe_column("rms[Rho]")
    assert "dimensionalization" in describe_column("RefForce")
    assert "reference origin" in describe_column("CMz")


def test_large_plot_preserves_spikes_gaps_and_source_indices():
    values = [0.] * 20000
    values[1234], values[1235], values[1236] = 100., -100., math.nan
    sampled = plot_sample_indices(values, list(range(len(values))))
    assert len(sampled) <= 8000
    assert sampled == sorted(sampled)
    assert {0, 1234, 1235, 1236, 19999} <= set(sampled)
