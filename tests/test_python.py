def test_komlos_split_python():
    import komlos_split

    a = [0.5, -0.5, 0.5, -0.5, 0.5, 0.5, -0.5, -0.5]
    x = komlos_split.guo_fang_lu(a, 2, 4)
    assert len(x) == 4
    assert all(s in (-1, 1) for s in x)
    assert komlos_split.discrepancy_inf(a, 2, 4, x) >= 0.0
