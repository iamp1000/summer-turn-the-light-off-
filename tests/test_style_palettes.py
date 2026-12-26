import pytest

from src.audio_dsp import MusicState
from src.config_schema import AudioConfig
from src.pipeline import tapo_hsv_to_rgb
from src.visual_styles import (
    STYLE_PALETTES,
    blend_zones_oklab,
    create_style_instances,
    sample_palette_oklab,
)


@pytest.mark.parametrize("mode", STYLE_PALETTES)
def test_named_palette_reaches_styles_and_switches_back(mode):
    config = AudioConfig(palette_mode=mode)
    state = MusicState(palette=[(23, 50, 70), (60, 40, 80)])
    styles = create_style_instances()
    for style in styles.values():
        style.set_params(palette_mode=config.palette_mode, smoothing=1.2)
        assert style.get_palette(state) == STYLE_PALETTES[mode]
        assert style.smoothing == pytest.approx(1.2)
        style.set_params(palette_mode="auto")
        assert style.get_palette(state) == state.palette


@pytest.mark.parametrize("mode", STYLE_PALETTES)
def test_palette_loop_and_crossfade(mode):
    stops = STYLE_PALETTES[mode]
    for hue, saturation, value in stops:
        assert 0 <= hue < 360
        assert 0 <= saturation <= 100
        assert 0 <= value <= 100

    loop = [sample_palette_oklab(stops, i / 200, cyclic=True) for i in range(201)]
    assert loop[0] == loop[-1]
    target = [(210, 80, 80)] * len(stops)
    frames = [blend_zones_oklab(stops, target, i / 100) for i in range(101)]
    assert frames[0] == stops
    assert frames[-1] == target
    # Hue wraps at 360. Compare adjacent samples in RGB to detect visible jumps.
    for samples in [loop, *zip(*frames)]:
        colors = [tapo_hsv_to_rgb(*sample) for sample in samples]
        for a, b in zip(colors, colors[1:]):
            assert max(abs(x - y) for x, y in zip(a, b)) < 0.05
