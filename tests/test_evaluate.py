from evaluate import tile_slices


def test_tile_slices_cover_image_edges():
    """分块切片必须覆盖最右侧和最下侧边缘。"""

    tiles = list(tile_slices(height=5, width=7, tile_size=4))

    assert [(r.start, r.stop, c.start, c.stop) for r, c in tiles] == [
        (0, 4, 0, 4),
        (0, 4, 4, 7),
        (4, 5, 0, 4),
        (4, 5, 4, 7),
    ]
