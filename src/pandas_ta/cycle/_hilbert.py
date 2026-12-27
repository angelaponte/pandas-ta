# -*- coding: utf-8 -*-
from numpy import arctan, cos, full, isnan, nan, pi, rad2deg, sin, zeros
from numba import njit
from pandas import DataFrame, Series



@njit(cache=True)
def nb_hilbert(x, start, with_phase):
    """The dominant cycle of ```x``` with John Ehlers's Hilbert Transform

    The transform starts at bar ```start```, like in the C code of TA Lib.
    Columns: period, phase, inphase, quadrature, sine, lead and trendmode.
    Only the results that need the phase take a loop over each cycle.
    """
    a, b, m = 0.0962, 0.5769, x.size
    result = full((m, 7), nan)

    price, detrended = zeros(m), zeros(m)
    i1, q1, i2, q2 = zeros(m), zeros(m), zeros(m), zeros(m)
    ji, jq, re, im = zeros(m), zeros(m), zeros(m), zeros(m)
    period, smooth, average = zeros(m), zeros(m), zeros(m)

    # A cycle has at most 50 bars, so there are few different angles
    sines, cosines = zeros((51, 51)), zeros((51, 51))
    if with_phase:
        for bars in range(1, 51):
            for j in range(bars):
                sines[bars, j] = sin(2 * pi * j / bars)
                cosines[bars, j] = cos(2 * pi * j / bars)

    days, phase, sine, lead = 0, 0.0, 0.0, 0.0
    for i in range(max(start, 6), m):
        k = 0.075 * period[i - 1] + 0.54

        price[i] = 0.4 * x[i] + 0.3 * x[i - 1] + 0.2 * x[i - 2] + 0.1 * x[i - 3]
        detrended[i] = k * (a * price[i] + b * price[i - 2] - b * price[i - 4] - a * price[i - 6])

        q1[i] = k * (a * detrended[i] + b * detrended[i - 2] - b * detrended[i - 4] - a * detrended[i - 6])
        i1[i] = detrended[i - 3]

        ji[i] = k * (a * i1[i] + b * i1[i - 2] - b * i1[i - 4] - a * i1[i - 6])
        jq[i] = k * (a * q1[i] + b * q1[i - 2] - b * q1[i - 4] - a * q1[i - 6])

        i2[i] = 0.2 * (i1[i] - jq[i]) + 0.8 * i2[i - 1]
        q2[i] = 0.2 * (q1[i] + ji[i]) + 0.8 * q2[i - 1]

        re[i] = 0.2 * (i2[i] * i2[i - 1] + q2[i] * q2[i - 1]) + 0.8 * re[i - 1]
        im[i] = 0.2 * (i2[i] * q2[i - 1] - q2[i] * i2[i - 1]) + 0.8 * im[i - 1]

        new = period[i - 1]
        if re[i] != 0 and im[i] != 0:
            new = 360 / rad2deg(arctan(im[i] / re[i]))
        new = max(min(new, 1.5 * period[i - 1]), 0.67 * period[i - 1])
        new = min(max(new, 6.0), 50.0)
        period[i] = 0.2 * new + 0.8 * period[i - 1]
        smooth[i] = 0.33 * period[i] + 0.67 * smooth[i - 1]
        if isnan(price[i]) or isnan(im[i]):
            break  # There is no period after a missing value

        result[i, 0] = smooth[i]
        result[i, 2], result[i, 3] = i1[i], q1[i]
        if not with_phase:
            continue

        # Phase of the dominant cycle
        bars = int(smooth[i] + 0.5)
        real = imaginary = total = 0.0
        for j in range(min(bars, i + 1)):
            real += sines[bars, j] * price[i - j]
            imaginary += cosines[bars, j] * price[i - j]
            total += x[i - j]

        previous = phase
        if imaginary != 0:
            phase = rad2deg(arctan(real / imaginary))
        elif real != 0:
            phase += 90 if real > 0 else -90
        phase += 90
        if smooth[i] > 0:  # One bar of lag of the smoothed price
            phase += 360 / smooth[i]
        if imaginary < 0:
            phase += 180
        if phase > 315:
            phase -= 360

        last_sine, last_lead = sine, lead
        sine, lead = sin(phase * pi / 180), sin((phase + 45) * pi / 180)
        result[i, 1], result[i, 4], result[i, 5] = phase, sine, lead

        # It is a trend, unless the sines cross or the phase changes as in a
        # cycle. It is always a trend when far away from the trend line.
        average[i] = total / bars if bars > 0 else 0.0
        line = 0.4 * average[i] + 0.3 * average[i - 1] + 0.2 * average[i - 2] + 0.1 * average[i - 3]

        trend = 1
        if (sine > lead and last_sine <= last_lead) or (sine < lead and last_sine >= last_lead):
            days, trend = 0, 0
        days += 1
        if days < 0.5 * smooth[i]:
            trend = 0
        change = phase - previous
        if smooth[i] != 0 and 0.67 * 360 / smooth[i] < change < 1.5 * 360 / smooth[i]:
            trend = 0
        if line != 0 and abs((price[i] - line) / line) >= 0.015:
            trend = 1
        result[i, 6] = trend

    return result


def hilbert(close: Series, phase: bool) -> DataFrame:
    """Columns of the Hilbert Transform. Like TA Lib, it skips 63 bars for
    results that need the ```phase``` and 32 bars for the others."""
    np_close = close.to_numpy()
    first = int(close.notna().to_numpy().argmax()) if close.size else 0

    result = full((close.size, 7), nan)
    result[first:] = nb_hilbert(np_close[first:], 37 if phase else 12, phase)
    result[:first + (63 if phase else 32)] = nan
    return DataFrame(result, index=close.index, columns=[
        "period", "phase", "inphase", "quadrature", "sine", "lead", "trendmode"
    ])
