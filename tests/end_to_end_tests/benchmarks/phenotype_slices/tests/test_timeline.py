from phenotype_slices_bench.timeline import pass_bounds, scan_cpu_percent, window_peaks


def test_scan_cpu_is_the_mean_of_at_least_five_samples_in_the_scan() -> None:
    events = ((1_000, "scan_start", ""), (3_000, "scan_done", ""))
    inside = [(1_000 + 500 * i, 100.0 * (i + 1)) for i in range(5)]
    cpu = [(500, 900.0), *inside, (3_500, 900.0)]
    assert scan_cpu_percent(events, cpu) == 300.0
    assert scan_cpu_percent(events, [cpu[0], *inside[1:]]) is None
    assert scan_cpu_percent(events[:1], cpu) is None


def test_each_pass_is_one_window_whichever_poll_saw_each_set() -> None:
    # Pass 1 of pop1 lands one poll after pop0's; pass 2 lands in one poll.
    events = (
        (0, "scan_start", ""),
        (100, "pass_end", "pop0"),
        (200, "pass_end", "pop1"),
        (400, "pass_end", "pop0"),
        (400, "pass_end", "pop1"),
    )
    bounds = pass_bounds(events)
    assert bounds == [0, 200, 400]
    # The sample on the 200 ms boundary belongs to the pass that ends there.
    samples = ((50, 10.0), (150, 30.0), (200, 40.0), (300, 20.0), (350, 25.0))
    assert window_peaks(samples, bounds) == [40.0, 25.0]


def test_a_run_without_scan_start_or_pass_end_has_no_windows() -> None:
    samples = ((50, 10.0),)
    no_scan = ((100, "pass_end", "pop0"),)
    no_pass = ((0, "scan_start", ""),)
    assert window_peaks(samples, pass_bounds(no_scan)) == []
    assert window_peaks(samples, pass_bounds(no_pass)) == []


def test_unequal_pass_lines_across_sets_give_no_windows() -> None:
    events = (
        (0, "scan_start", ""),
        (100, "pass_end", "pop0"),
        (100, "pass_end", "pop1"),
        (200, "pass_end", "pop0"),
    )
    assert pass_bounds(events) == []
