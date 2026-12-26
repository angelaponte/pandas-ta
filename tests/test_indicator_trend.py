# -*- coding: utf-8 -*-
from pandas import DataFrame, Series, read_csv
import pandas.testing as pdt
import talib as tal

import pandas_ta as ta

from .config import sample_data



sample_adx_data = read_csv(
    f"data/ADX_D.csv",
    index_col=0,
    parse_dates=True,
    # date_format="%f"
    date_format="%m/%d/%Y %I:%M:%S `%p"
)

expected_tv_adx = DataFrame({
    "ADX_14": [
        None, None, None, None, None, None,
        None, None, None, None, None, None,
        None, None, 9.874338, 10.408195, 10.799274,
    ],
    "DMP_14": [
        None, 13.686598, 14.247809, 13.436449, 17.946530, 17.193874,
        19.214901, 17.860325, 16.899406, 16.207983, 15.998908, 15.202702,
        14.621306, 14.303707, 13.451093, 12.932243, 12.840198
    ],
    "DMN_14": [
        None, 21.954010, 21.055379, 23.102292, 21.120552, 20.234781,
        18.827331, 19.298744, 19.029033, 18.250478, 17.414460, 16.772558,
        16.131126, 15.780731, 19.097781, 18.361121, 17.689287
    ]
})


# TA Lib style Tests
def test_adx(df):
    result = ta.adx(df.high, df.low, df.close, talib=False)
    assert isinstance(result, DataFrame)
    assert result.name == "ADX_14"
    assert len(result.columns) == 4

    # Initial values differ, so compare after they have converged
    high, low, close = sample_data.high, sample_data.low, sample_data.close
    expecteddf = DataFrame({
        "ADX_14": tal.ADX(high, low, close),
        "DMP_14": tal.PLUS_DI(high, low, close),
        "DMN_14": tal.MINUS_DI(high, low, close)
    })
    for talib in (True, False):
        result = ta.adx(high, low, close, talib=talib)
        pdt.assert_frame_equal(result[expecteddf.columns].iloc[300:], expecteddf.iloc[300:])

    result = ta.adx(df.high, df.low, df.close)
    assert isinstance(result, DataFrame)
    assert result.name == "ADX_14"

    # TV Test
    df = sample_adx_data
    result = ta.adx(df.high, df.low, df.close, tvmode=True)
    assert isinstance(result, DataFrame)
    assert result.name == "ADX_14"

    result = result.iloc[13:]
    result.drop(result.columns[1], axis=1, inplace=True)
    result.reset_index(drop=True, inplace=True)
    pdt.assert_frame_equal(result, expected_tv_adx)


def test_alphatrend(df):
    result = ta.alphatrend(df.open, df.high, df.low, df.close)
    assert isinstance(result, DataFrame)
    assert result.name == "ALPHAT_14_1_50"


def test_amat(df):
    result = ta.amat(df.close)
    assert isinstance(result, DataFrame)
    assert result.name == "AMATe_8_21_2"


def test_aroon(df):
    result = ta.aroon(df.high, df.low, talib=False)
    assert isinstance(result, DataFrame)
    assert result.name == "AROON_14"

    expected = tal.AROON(df.high, df.low)
    expecteddf = DataFrame({"AROOND_14": expected[0], "AROONU_14": expected[1]})
    pdt.assert_frame_equal(result.iloc[:, :2], expecteddf)

    result = ta.aroon(df.high, df.low)
    assert isinstance(result, DataFrame)
    assert result.name == "AROON_14"


def test_aroon_osc(df):
    result = ta.aroon(df.high, df.low, talib=False)
    assert isinstance(result, DataFrame)
    assert result.name == "AROON_14"

    expected = tal.AROONOSC(df.high, df.low)
    pdt.assert_series_equal(result.iloc[:, 2], expected, check_names=False)


def test_chop(df):
    result = ta.chop(df.high, df.low, df.close, ln=False)
    assert isinstance(result, Series)
    assert result.name == "CHOP_14_1_100.0"

    result = ta.chop(df.high, df.low, df.close, ln=True)
    assert isinstance(result, Series)
    assert result.name == "CHOPln_14_1_100.0"


def test_cksp(df):
    result = ta.cksp(df.high, df.low, df.close, tvmode=False)
    assert isinstance(result, DataFrame)
    assert result.name == "CKSP_10_3_20"

    result = ta.cksp(df.high, df.low, df.close, tvmode=True)
    assert isinstance(result, DataFrame)
    assert result.name == "CKSP_10_1_9"


def test_decay(df):
    result = ta.decay(df.close)
    assert isinstance(result, Series)
    assert result.name == "LDECAY_1"

    result = ta.decay(df.close, mode="exp")
    assert isinstance(result, Series)
    assert result.name == "EXPDECAY_1"

    tulip = Series([0, 0, 0, 1, 0, 0, 0, 1, 0, 0])
    expected = Series([0, 0, 0, 1, 0.75, 0.5, 0.25, 1, 0.75, 0.5])
    result = ta.decay(tulip, length=4, mode="linear")
    assert isinstance(result, Series)
    assert result.name == "LDECAY_4"
    pdt.assert_series_equal(result, expected, check_names=False)


def test_decreasing(df):
    result = ta.decreasing(df.close)
    assert isinstance(result, Series)
    assert result.name == "DEC_1"

    result = ta.decreasing(df.close, length=3, strict=True)
    assert isinstance(result, Series)
    assert result.name == "SDEC_3"


def test_dpo(df):
    result = ta.dpo(df.close)
    assert isinstance(result, Series)
    assert result.name == "DPO_20"


def test_ht_trendline(df):
    # Recursive: the initial values depend on the start, afterwards they converge
    result = ta.ht_trendline(sample_data.close, talib=False)
    assert isinstance(result, Series)
    assert result.name == "HT_TL"
    expected = tal.HT_TRENDLINE(sample_data.close)
    pdt.assert_series_equal(
        result.iloc[300:], expected.iloc[300:], check_names=False
    )

    result = ta.ht_trendline(df.close)
    pdt.assert_series_equal(result, tal.HT_TRENDLINE(df.close), check_names=False)


def test_increasing(df):
    result = ta.increasing(df.close)
    assert isinstance(result, Series)
    assert result.name == "INC_1"

    result = ta.increasing(df.close, length=3, strict=True)
    assert isinstance(result, Series)
    assert result.name == "SINC_3"


def test_long_run(df):
    result = ta.long_run(df.open, df.close)
    assert isinstance(result, Series)
    assert result.name == "LR_2"


def test_psar(df):
    high, low = sample_data.high, sample_data.low
    for args, kwargs in [
        ((0.02, 0.2), {}), ((0.05, 0.1), {"af": 0.05, "max_af": 0.1})
    ]:
        result = ta.psar(high, low, **kwargs)
        assert isinstance(result, DataFrame)
        long, short = result.iloc[:, 0], result.iloc[:, 1]
        assert not (long.notna() & short.notna()).any()
        pdt.assert_series_equal(
            long.fillna(short), tal.SAR(high, low, *args), check_names=False
        )
    assert ta.psar(high, low).name == "PSAR_0.02_0.2"

    # Different initial value and step
    result = ta.psar(high, low, af0=0.03, af=0.01, max_af=0.1)
    expected = tal.SAREXT(high, low, 0, 0, *([0.03, 0.01, 0.1] * 2)).abs()
    pdt.assert_series_equal(
        result.iloc[:, 0].fillna(result.iloc[:, 1]), expected, check_names=False
    )


def test_qstick(df):
    result = ta.qstick(df.open, df.close)
    assert isinstance(result, Series)
    assert result.name == "QS_10"


def test_rwi(df):
    result = ta.rwi(df.high, df.low, df.close)
    assert isinstance(result, DataFrame)
    assert result.name == "RWI_14"


def test_short_run(df):
    result = ta.short_run(df.close, df.open)
    assert isinstance(result, Series)
    assert result.name == "SR_2"


def test_trendflex(df):
    result = ta.trendflex(df.close)
    assert isinstance(result, Series)
    assert result.name == "TRENDFLEX_20_20_0.04"


def test_vhf(df):
    result = ta.vhf(df.high, df.low, df.close)
    assert isinstance(result, Series)
    assert result.name == "VHF_28"


def test_vortex(df):
    result = ta.vortex(df.high, df.low, df.close)
    assert isinstance(result, DataFrame)
    assert result.name == "VTX_14"


def test_zigzag(df):
    result = ta.zigzag(df.high, df.low)
    assert isinstance(result, DataFrame)
    assert result.name == "ZIGZAG_5.0%_10"
    pdt.assert_frame_equal(ta.zigzag(df.high, df.low, df.close), result)
    pdt.assert_frame_equal(ta.zigzag(df.high, df.low, backtest=True), result)

    high, low = sample_data.high, sample_data.low
    result = ta.zigzag(high, low, backtest=False).dropna()
    swing, value = result.iloc[:, 0], result.iloc[:, 1]
    assert result.shape[0] > 100

    # Highs and lows alternate
    assert (swing.diff().abs().iloc[1:] == 2).all()
    # Every value is the high (or low) of it's bar
    is_high = swing == 1
    pdt.assert_series_equal(value[is_high], high[swing[is_high].index], check_names=False)
    pdt.assert_series_equal(value[~is_high], low[swing[~is_high].index], check_names=False)
    # Every swing is larger than the deviation
    move = 100 * (value / value.shift(1) - 1).abs().iloc[1:]
    assert (move > 5).all()
    pdt.assert_series_equal(result.iloc[1:, 2], move, check_names=False)


# DataFrame Extension Tests
def test_ext_adx(df):
    df.ta.adx(append=True)
    assert list(df.columns[-4:]) == [
        "ADX_14", "ADXR_14_2", "DMP_14", "DMN_14"
    ]


def test_ext_alphatrend(df):
    df.ta.alphatrend(append=True)
    assert list(df.columns[-2:]) == ["ALPHAT_14_1_50", "ALPHATl_14_1_50_2"]


def test_ext_amat(df):
    df.ta.amat(append=True)
    assert list(df.columns[-2:]) == ["AMATe_LR_8_21_2", "AMATe_SR_8_21_2"]


def test_ext_aroon(df):
    df.ta.aroon(append=True)
    assert list(df.columns[-3:]) == ["AROOND_14", "AROONU_14", "AROONOSC_14"]


def test_ext_chop(df):
    df.ta.chop(ln=False, append=True)
    assert df.columns[-1] == "CHOP_14_1_100.0"

    df.ta.chop(ln=True, append=True)
    assert df.columns[-1] == "CHOPln_14_1_100.0"


def test_ext_cksp(df):
    df.ta.cksp(tvmode=False, append=True)
    assert list(df.columns[-2:]) == ["CKSPl_10_3_20", "CKSPs_10_3_20"]

    df.ta.cksp(tvmode=True, append=True)
    assert list(df.columns[-2:]) == ["CKSPl_10_1_9", "CKSPs_10_1_9"]


def test_ext_decay(df):
    df.ta.decay(append=True)
    assert df.columns[-1] == "LDECAY_1"

    df.ta.decay(mode="exp", append=True)
    assert df.columns[-1] == "EXPDECAY_1"


def test_ext_decreasing(df):
    df.ta.decreasing(append=True)
    assert df.columns[-1] == "DEC_1"

    df.ta.decreasing(length=3, strict=True, append=True)
    assert df.columns[-1] == "SDEC_3"


def test_ext_dpo(df):
    df.ta.dpo(append=True)
    assert df.columns[-1] == "DPO_20"


def test_ext_ht_trendline(df):
    df.ta.ht_trendline(append=True)
    assert df.columns[-1] == "HT_TL"


def test_ext_increasing(df):
    df.ta.increasing(append=True)
    assert df.columns[-1] == "INC_1"

    df.ta.increasing(length=3, strict=True, append=True)
    assert df.columns[-1] == "SINC_3"


def test_ext_long_run(df):
    result = df.ta.long_run(append=True)
    assert df.shape == result.shape

    fast, slow = df.ta.ema(8), df.ta.ema(21)
    df.ta.long_run(fast, slow, append=True)
    assert df.columns[-1] == "LR_2"


def test_ext_psar(df):
    df.ta.psar(append=True)
    expected = [
        "PSARl_0.02_0.2", "PSARs_0.02_0.2",
        "PSARaf_0.02_0.2", "PSARr_0.02_0.2"
    ]
    assert list(df.columns[-4:]) == expected


def test_ext_qstick(df):
    df.ta.qstick(append=True)
    assert df.columns[-1] == "QS_10"


def test_ext_rwi(df):
    df.ta.rwi(append=True)
    assert list(df.columns[-2:]) == ["RWIh_14", "RWIl_14"]


def test_ext_short_run(df):
    result = df.ta.short_run(append=True)
    assert df.shape == result.shape

    fast, slow = df.ta.ema(8), df.ta.ema(21)
    df.ta.short_run(fast, slow, append=True)
    assert df.columns[-1] == "SR_2"


def test_ext_trendflex(df):
    df.ta.trendflex(append=True)
    assert df.columns[-1] == "TRENDFLEX_20_20_0.04"


def test_ext_vhf(df):
    df.ta.vhf(append=True)
    assert df.columns[-1] == "VHF_28"


def test_ext_vortex(df):
    df.ta.vortex(append=True)
    assert list(df.columns[-2:]) == ["VTXP_14", "VTXM_14"]


def test_ext_zigzag(df):
    df.ta.zigzag(append=True)
    assert list(df.columns[-3:]) == [
        "ZIGZAGs_5.0%_10", "ZIGZAGv_5.0%_10", "ZIGZAGd_5.0%_10"
    ]
